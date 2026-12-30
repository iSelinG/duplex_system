"""接管候选、等待、撤销、状态回滚与事件时间。"""
from ..block_clock import block_event_ms
from .core import COMPLETE, IDLE, INCOMPLETE, NONIDLE, STATES, IntentGate, resolve_hold_scope
import torch
import math


class StateStream:
    """Outer event policy. All input timestamps use the absolute input-audio clock."""

    def __init__(
        self,
        hold_ms=0,
        reset_decoder=None,
        *,
        decoder=None,
        cancel_feedback=None,
        on_transition=None,
        reset_on_confirm=False,
        speaking_source="vad",
        hold_scope=None,
        reset_on_candidate=False,
        cancel_while_voiced=False,
        barge_in_threshold=None,
        confirmation_mode="1",
    ):
        if type(hold_ms) is not int or hold_ms < 0:
            raise ValueError("hold_ms must be a nonnegative integer")
        if speaking_source not in ("vad", "segment"):
            raise ValueError("Unknown speaking source")
        mode = getattr(decoder, "finalize_mode", None)
        hold_scope = resolve_hold_scope(
            mode, hold_scope, cancel_feedback, reset_on_candidate
        )
        self.report_model_state = mode == "argmax"
        if hold_scope not in ("round", "posthoc"):
            raise ValueError("Unknown hold scope")
        self.posthoc = hold_scope == "posthoc"
        if reset_on_candidate and not self.posthoc:
            raise ValueError("Candidate reset requires a post-hoc hold")
        self.reset_on_candidate = reset_on_candidate
        self.cancel_while_voiced = bool(cancel_while_voiced)
        self.round_index = -1
        self.now_ms = 0
        self.last_resume_ms = None
        self.speaking_source = speaking_source
        self.voiced = False
        self.end_reason = None
        self.reset_on_confirm = reset_on_confirm
        self.hold_ms = hold_ms
        if decoder is not None and reset_decoder is not None:
            raise ValueError("Pass decoder or reset_decoder, not both")
        if cancel_feedback is None:
            cancel_feedback = (
                "incomplete" if decoder is not None and not self.posthoc else "none"
            )
        if self.posthoc and cancel_feedback != "none":
            raise ValueError("Post-hoc hold requires cancel_feedback=none")
        if cancel_feedback not in ("incomplete", "nonidle", "none"):
            raise ValueError("Unknown cancel_feedback")
        if cancel_feedback != "none" and decoder is None:
            raise ValueError("Cancel feedback requires a bound decoder")
        self.decoder = decoder
        self.intent_gate = getattr(decoder, "intent_gate", None)
        if confirmation_mode != "1" and barge_in_threshold is None:
            raise ValueError("连续确认需要指定话权阈值")
        if barge_in_threshold is not None:
            if self.intent_gate is None:
                raise ValueError("Streaming barge-in requires a version 2 intent head")
            self.intent_gate = decoder.intent_gate = IntentGate(
                getattr(decoder.model.config, "soulx_intent", None),
                self.intent_gate.accept,
                barge_in_threshold, mode=confirmation_mode,
            )
        self.barge_in_threshold = self.intent_gate.barge if self.intent_gate else None
        self._reset_barge_in_step()
        self.cancel_state = {
            "incomplete": INCOMPLETE,
            "nonidle": NONIDLE,
            "none": None,
        }[cancel_feedback]
        self.reset_decoder = (
            decoder.start_segment if decoder is not None else reset_decoder
        )
        self.on_transition = on_transition
        self.segment_active = False
        self._clear_pending()

    def _reset_barge_in_step(self):
        self.last_barge_in_eligible = False
        self.last_barge_in_active = self.last_barge_in_triggered = False

    @property
    def barge_in_active(self):
        return self.intent_gate is not None and self.intent_gate.held

    def _clear_pending(self):
        self.pending = None
        self._pending_barge_in = False
        self._checkpoint = None
        self._tail = []

    def start_segment(self, start_ms=0):
        if not math.isfinite(start_ms) or start_ms < 0:
            raise ValueError("Invalid segment start")
        if self.segment_active:
            self.end_segment(reason="segment_reset")
        if self.reset_decoder is not None:
            self.reset_decoder()
        self.segment_active = True
        self.end_reason = None
        self.voiced = False
        self.round_index += 1
        self.start_ms = start_ms
        # A buffered pre-roll origin can precede the recording-level hold clock.
        self.now_ms = max(self.now_ms, start_ms) if self.posthoc else start_ms
        self.previous = None
        self.last_intent_prob = self.last_intent_suppressed = None
        self._reset_barge_in_step()
        if not self.posthoc:
            self.last_resume_ms = None
        self.block_index = 0
        self.run_confirmed = False

    def _record(self, kind, candidate, at_ms, reason=None, **detail):
        if self.on_transition is not None:
            self.on_transition(
                {
                    **candidate,
                    "kind": kind,
                    "at_ms": at_ms,
                    "deadline_ms": candidate["available_ms"] + self.hold_ms,
                    "reason": reason,
                    **detail,
                }
            )

    def _cancel(self, now_ms, reason="speech_resumed"):
        detail = {}
        # A cancelled C was a pause within the same turn. Do not emit another
        # playback-stop edge, even when the decoder replays buffered blocks.
        if (
            self.segment_active
            and self._pending_barge_in
            and self.pending.get("round_index", self.round_index) == self.round_index
        ):
            self.intent_gate.reset(held=True)
            # Re-arm the next C even in post-hoc mode, where KV is unchanged.
            if self.previous == COMPLETE:
                self.previous = INCOMPLETE
        if self._checkpoint is not None:
            self.decoder.restore_feedback(self._checkpoint, self.cancel_state)
            replayed = [
                self._decode(pair, speaking, live=False)[0]
                for pair, speaking in self._tail
            ]
            # Re-arm at the observed onset. Replayed blocks update model history only.
            self.previous = self.cancel_state
            self.run_confirmed = False
            if self.on_transition is not None:
                detail = {
                    "feedback_state_id": self.cancel_state,
                    "kv_prefix_tokens": int(self._checkpoint[0]),
                    "replayed_state_ids": torch.cat(replayed).tolist()
                    if replayed
                    else [],
                    "replayed_blocks": len(replayed),
                }
        self._record("cancel", self.pending, now_ms, reason, **detail)
        self._clear_pending()

    @property
    def deadline_ms(self):
        return (
            None
            if self.pending is None
            else self.pending["available_ms"] + self.hold_ms
        )

    def advance(self, now_ms, *, speech_resumed=False):
        """Call on causal speech onset or timer. Speech at the deadline can cancel."""
        if not self.segment_active and not self.posthoc:
            raise ValueError("Call start_segment before processing audio")
        if not math.isfinite(now_ms) or now_ms < self.now_ms:
            raise ValueError("Expected a monotonic input-audio clock")
        self.now_ms = now_ms
        if speech_resumed:
            self.last_resume_ms = now_ms
        deadline = self.deadline_ms
        if deadline is None:
            return []
        if speech_resumed and now_ms <= deadline:
            self._cancel(now_ms)
        elif now_ms >= deadline:
            event = dict(self.pending, deadline_ms=deadline, confirmed_ms=now_ms)
            self._record("confirm", self.pending, now_ms)
            self._clear_pending()
            if (
                self.segment_active
                and event.get("round_index", self.round_index) == self.round_index
            ):
                self.run_confirmed = self.previous == COMPLETE
            if self.reset_on_confirm and not self.posthoc:
                self.end_segment(reason="confirmed")
            return [event]
        return []

    def accept_vad(self, mark, *, start_on_silero=False, end_on_silence=False):
        """Consume one causal Silero edge. Return a new pre-roll origin (if opened) and events."""
        at = mark["frame_end_ms"]
        opened = None
        resumed = (
            mark["voiced"]
            if self.cancel_while_voiced
            else mark.get("speech_resumed", mark["voiced"])
        )
        events = (
            self.advance(at, speech_resumed=resumed)
            if self.segment_active or self.posthoc
            else []
        )
        if start_on_silero and not self.segment_active and mark["start_ms"] is not None:
            opened = mark["start_ms"]
            self.start_segment(opened)
            self.advance(at, speech_resumed=True)
        self.voiced = mark["voiced"]
        if self.segment_active and end_on_silence and mark["end"]:
            self.end_segment(reason="vad_end")
        return opened, events

    @property
    def speaking(self):
        return self.voiced if self.speaking_source == "vad" else self.segment_active

    def observe(self, state_id, available_ms, *, warmup=False):
        """One raw biased decoder decision. Public nonidle during hold is output-only."""
        if self.decoder is not None:
            raise ValueError("Use push(audio_ids, available_ms) with a bound decoder")
        if not self.segment_active:
            raise ValueError("Call start_segment before processing blocks")
        return self._observe(state_id, available_ms, warmup, self.advance(available_ms))

    def _decode(self, audio_ids, speaking, *, live):
        if self.barge_in_threshold is not None:
            return self.decoder.push(audio_ids, speaking=speaking, live=live)
        return self.decoder.push(audio_ids, speaking=speaking)

    def push(self, audio_ids, available_ms, *, warmup=False, speaking=None):
        """Decode live audio; return predicted ID, raw logits, public ID and confirmed events."""
        if self.decoder is None:
            raise ValueError("push requires a bound decoder")
        events = self.advance(available_ms)
        self.last_intent_prob = self.last_intent_suppressed = None
        self._reset_barge_in_step()
        if not self.segment_active:
            return None, None, IDLE, events
        if speaking is None:
            speaking = self.speaking
        state, raw = self._decode(
            audio_ids, speaking, live=not warmup and self.pending is None
        )
        # A zero hold can reset the decoder inside _observe.
        self.last_intent_prob = getattr(self.decoder, "last_intent_prob", None)
        self.last_intent_suppressed = getattr(
            self.decoder, "last_intent_suppressed", None
        )
        if self._checkpoint is not None:
            self._tail.append((audio_ids.detach().clone(), speaking))
        state_id = state.item()
        if self.barge_in_threshold is not None:
            self.last_barge_in_eligible = self.intent_gate.eligible
            self.last_barge_in_triggered = self.intent_gate.triggered
            self.last_barge_in_active = self.intent_gate.active
        reported, events = self._observe(state_id, available_ms, warmup, events)
        return state, raw, reported, events

    def _observe(self, state_id, available_ms, warmup, events):
        if state_id not in range(len(STATES)):
            raise ValueError("Invalid state index")
        event_ms = block_event_ms(self.block_index, self.start_ms)
        if warmup:
            self.block_index += 1
            return state_id, events
        previous = self.previous
        self.previous = state_id
        if state_id != COMPLETE:
            self.run_confirmed = False
        elif previous != COMPLETE:
            self.run_confirmed = False
            candidate = {
                "block_index": self.block_index,
                "event_ms": event_ms,
                "available_ms": available_ms,
            }
            if self.posthoc:
                candidate["round_index"] = self.round_index
            self._record("candidate", candidate, available_ms)
            if self.pending is not None:
                self._record(
                    "suppress", candidate, available_ms, "earlier_candidate_pending"
                )
            else:
                self.pending = candidate
                # The C block still carries ownership. Clear on the next block,
                # retaining a snapshot only until the hold confirms or cancels.
                self._pending_barge_in = self.last_barge_in_active
                if self.hold_ms and self.cancel_state is not None:
                    self._checkpoint = self.decoder.feedback_checkpoint()
                if self.hold_ms and (
                    self.last_resume_ms == available_ms
                    or (self.cancel_while_voiced and self.voiced)
                ):
                    reason = (
                        "speech_resumed"
                        if self.last_resume_ms == available_ms
                        else "voiced"
                    )
                    self._cancel(available_ms, reason=reason)
                    if self.cancel_state is not None:
                        state_id = self.cancel_state
        self.block_index += 1
        events.extend(self.advance(available_ms))
        reported = state_id
        if (
            not self.report_model_state
            and state_id == COMPLETE
            and not self.run_confirmed
        ):
            reported = NONIDLE
        if self.reset_on_candidate and state_id == COMPLETE:
            # The decoder round ends on its verdict, even if the host cancels it.
            self.end_segment(reason="model_complete")
        return reported, events

    def end_segment(self, *, reason="segment_end"):
        if not self.posthoc or reason == "eof":
            if self.pending is not None:
                self._record("drop", self.pending, self.now_ms, reason)
            self._clear_pending()
        was_active = self.segment_active
        self.segment_active = False
        if self.intent_gate is not None:
            self.intent_gate.reset()
        self.end_reason = reason
        if (
            was_active
            and (self.reset_on_confirm or self.posthoc)
            and self.reset_decoder is not None
        ):
            self.reset_decoder()


def replay(
    states,
    availability_ms,
    speech_resumed_ms,
    observed_until_ms,
    hold_ms,
    *,
    on_transition=None,
):
    """Offline from block zero. Only inspect onsets and timers as their time arrives."""
    policy = StateStream(hold_ms, on_transition=on_transition)
    policy.start_segment()
    return drive_stream(
        policy,
        states,
        availability_ms,
        speech_resumed_ms,
        observed_until_ms,
        policy.observe,
    )


def drive_stream(
    policy, blocks, availability_ms, speech_resumed_ms, observed_until_ms, observe
):
    """Deliver only evidence available at this time, with onsets before equal-time timers/blocks."""
    events = []
    onsets = iter(speech_resumed_ms)
    onset = next(onsets, None)

    def advance_to(at):
        nonlocal onset
        while onset is not None and onset <= at:
            deadline = policy.deadline_ms
            if deadline is not None and deadline < onset:
                events.extend(policy.advance(deadline))
            events.extend(policy.advance(onset, speech_resumed=True))
            onset = next(onsets, None)
        deadline = policy.deadline_ms
        if deadline is not None and deadline <= at:
            events.extend(policy.advance(deadline))
        events.extend(policy.advance(at))

    for block, available in zip(blocks, availability_ms, strict=True):
        advance_to(available)
        _, confirmed = observe(block, available)
        events.extend(confirmed)
    advance_to(observed_until_ms)
    if onset is not None:
        raise ValueError("Speech onset after EOF or invalid onset timestamp")
    policy.end_segment(reason="eof")
    return events
