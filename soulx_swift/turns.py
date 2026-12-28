"""State decisions and causal product events for the 160 ms backends."""

import math

import torch

from .block_clock import block_event_ms
from .data import STATES

IDLE, NONIDLE, COMPLETE, INCOMPLETE, BACKCHANNEL = range(len(STATES))
DEFAULT_IDLE_THRESHOLD = 0.75


def effective_complete_threshold(mode, threshold):
    return 0.5 if mode == "allowed" and threshold is None else threshold


def check_argmax_options(
    bias,
    nonidle_min_complete_prob,
    raw_complete_threshold,
    idle_threshold,
    minimal_fsm,
    allowed_next,
    force_first_nonidle,
):
    if (
        bias != 0
        or nonidle_min_complete_prob != 0
        or raw_complete_threshold is not None
        or idle_threshold != DEFAULT_IDLE_THRESHOLD
        or minimal_fsm
        or allowed_next is not None
        or force_first_nonidle
    ):
        raise ValueError(
            "argmax requires unbiased logits, no thresholds and no FSM overrides"
        )


def resolve_hold_scope(finalize_mode, hold_scope, cancel_feedback, reset_on_candidate):
    if finalize_mode == "argmax":
        if (
            hold_scope not in (None, "posthoc")
            or cancel_feedback not in (None, "none")
            or reset_on_candidate
        ):
            raise ValueError(
                "argmax requires posthoc hold, no cancel feedback and no candidate reset"
            )
        return "posthoc"
    return "round" if hold_scope is None else hold_scope


def biased_logits(logits, complete_bias, nonidle_min_complete_prob=0.0):
    if not math.isfinite(complete_bias):
        raise ValueError("complete_bias must be finite")
    if not 0 <= nonidle_min_complete_prob <= 1:
        raise ValueError("nonidle_min_complete_prob must be in [0, 1]")
    if complete_bias:
        logits = logits.float().clone()
        offset = complete_bias
        if complete_bias > 0 and nonidle_min_complete_prob > 0:
            eligible = (logits.argmax(-1) != NONIDLE) | (
                logits.softmax(-1)[..., COMPLETE] >= nonidle_min_complete_prob
            )
            offset = eligible * complete_bias
        logits[..., COMPLETE] += offset
    return logits


def validate_intent_threshold(value):
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Intent threshold must be finite and in [0, 1]")
    return float(value)


def intent_thresholds(intent, accept, barge):
    """In v2 a single configured threshold applies to every acquisition."""
    accept = validate_intent_threshold(accept)
    barge = validate_intent_threshold(barge)
    if (intent or {}).get("version") == 2:
        return (barge if accept is None else accept, accept if barge is None else barge)
    return accept, barge


def intent_decision(
    logits, intent_prob, accept_intent_threshold=None, complete_bias=0.0
):
    """A low-intent complete becomes idle before feedback and before hold."""
    if logits.shape[-1] != 4 or intent_prob.shape != logits.shape[:-1]:
        raise ValueError(
            "Expected four state logits and one intent probability per block"
        )
    threshold = validate_intent_threshold(accept_intent_threshold)
    chosen = biased_logits(logits, complete_bias).argmax(-1)
    if threshold is None:
        return chosen, torch.zeros_like(chosen, dtype=torch.bool)
    suppressed = (chosen == COMPLETE) & ~(intent_prob >= threshold)
    return chosen.masked_fill(suppressed, IDLE), suppressed


class IntentGate:
    """One decoder's floor history. Resolve C before it becomes the next input."""

    def __init__(self, intent, accept=None, barge=None):
        self.accept, self.barge = intent_thresholds(intent, accept, barge)
        if self.barge is not None and (intent or {}).get("version") != 2:
            raise ValueError("Streaming barge-in requires a version 2 intent head")
        self.reset()

    def reset(self, *, held=False):
        self.held = held
        self.in_complete = False
        self.eligible = self.triggered = self.active = False

    def _step(self, candidate, prob, *, live):
        # Consecutive C blocks belong to one accepted event. A score dip
        # inside the run must not insert an idle and create a second event.
        complete = candidate == COMPLETE
        continuing = self.in_complete and complete
        owned = self.held or continuing
        self.eligible = live and candidate != IDLE and not owned
        threshold = self.accept if complete else self.barge
        accepted = owned or ((complete or self.eligible) and bool(prob >= threshold))
        self.triggered = self.eligible and accepted
        self.active = live and (self.held or self.triggered)
        # Pre-roll, blocks inside a hold and KV replay cannot claim a turn.
        self.in_complete = continuing or (live and complete and accepted)
        if live:
            self.held = self.active and not complete
        return complete and not accepted

    def decide(self, logits, prob, bias, *, live=True):
        if self.barge is None:
            return intent_decision(logits, prob, self.accept, bias)
        candidate = biased_logits(logits, bias).argmax(-1)
        blocked = self._step(candidate.item(), prob, live=live)
        return (
            torch.full_like(candidate, IDLE) if blocked else candidate,
            torch.full_like(candidate, blocked, dtype=torch.bool),
        )

    def sequence(self, logits, prob, bias):
        """Teacher-forced logits for one recording, with predicted floor history."""
        self.reset()
        if self.barge is None:
            return intent_decision(logits, prob, self.accept, bias)[0].cpu()
        candidates = biased_logits(logits, bias).argmax(-1).cpu()
        # Transfer both columns once. No device synchronization per block.
        blocked = [
            self._step(state, p, live=True)
            for state, p in zip(candidates.tolist(), prob.cpu(), strict=True)
        ]
        return candidates.masked_fill(torch.tensor(blocked, dtype=torch.bool), IDLE)


def check_four_state_options(
    finalize_mode,
    complete_bias,
    nonidle_min_complete_prob,
    raw_complete_threshold,
    idle_threshold,
    minimal_fsm,
    allowed_next,
    force_first_nonidle,
):
    if (
        finalize_mode not in ("raw", "argmax")
        or (finalize_mode == "argmax" and complete_bias)
        or nonidle_min_complete_prob
        or raw_complete_threshold is not None
        or idle_threshold != DEFAULT_IDLE_THRESHOLD
        or minimal_fsm
        or allowed_next is not None
        or force_first_nonidle
    ):
        raise ValueError(
            "Four-state inference requires argmax or raw (optional bias in raw), "
            "without legacy five-state FSM or confidence overrides"
        )


def allowed_state_mask(table, device=None):
    """Build a 5x5 whitelist from a JSON object keyed by canonical state names."""
    if not isinstance(table, dict) or set(table) != set(STATES):
        raise ValueError("FSM must define all five source states by name")
    rows = []
    for name in STATES:
        targets = table[name]
        if (
            not isinstance(targets, list)
            or not targets
            or any(t not in STATES for t in targets)
        ):
            raise ValueError(f"Invalid allowed targets for {name}")
        rows.append([t in targets for t in STATES])
    return torch.tensor(rows, device=device, dtype=torch.bool)


def transition_logits(
    logits, previous, bias, nonidle_min_complete_prob, minimal_fsm, allowed_next=None
):
    scores = biased_logits(logits, bias, nonidle_min_complete_prob)
    if allowed_next is not None:
        return scores.masked_fill(~allowed_next[previous.clamp_min(0)], -torch.inf)
    if minimal_fsm:
        scores = scores.clone()
        # The uninitialized header (-1) starts a round in idle.
        forbidden = (previous < 0) | (previous == IDLE) | (previous == COMPLETE)
        scores[..., COMPLETE].masked_fill_(forbidden, -torch.inf)
    return scores


def next_states(
    logits,
    previous,
    complete_bias=0.0,
    nonidle_min_complete_prob=0.0,
    *,
    speaking=False,
    raw_complete_threshold=None,
    finalize_mode="raw",
    idle_threshold=DEFAULT_IDLE_THRESHOLD,
    minimal_fsm=False,
    allowed_next=None,
    force_first_nonidle=False,
):
    """Finalize the state before embedding it into the next block's history."""
    if logits.shape[-1] == 4:
        check_four_state_options(
            finalize_mode,
            complete_bias,
            nonidle_min_complete_prob,
            raw_complete_threshold,
            idle_threshold,
            minimal_fsm,
            allowed_next,
            force_first_nonidle,
        )
        # An acknowledged utterance can legitimately end with nonidle -> idle.
        return biased_logits(logits, complete_bias).argmax(-1)
    if finalize_mode == "argmax":
        check_argmax_options(
            complete_bias,
            nonidle_min_complete_prob,
            raw_complete_threshold,
            idle_threshold,
            minimal_fsm,
            allowed_next,
            force_first_nonidle,
        )
        return logits.argmax(-1)
    scores = transition_logits(
        logits,
        previous,
        complete_bias,
        nonidle_min_complete_prob,
        minimal_fsm,
        allowed_next,
    )
    state = scores.argmax(-1)
    if raw_complete_threshold is not None and not 0 <= raw_complete_threshold <= 1:
        raise ValueError("raw_complete_threshold must be in [0, 1]")
    if finalize_mode == "allowed":
        if not 0 <= idle_threshold <= 1:
            raise ValueError("idle_threshold must be in [0, 1]")
        complete_threshold = effective_complete_threshold(
            finalize_mode, raw_complete_threshold
        )
        confidence = (
            scores.float().softmax(-1).gather(-1, state.unsqueeze(-1)).squeeze(-1)
        )
        speaking = torch.as_tensor(speaking, dtype=torch.bool, device=state.device)
        weak_complete = (
            (state == COMPLETE) & speaking & (confidence <= complete_threshold)
        )
        weak_idle = (state == IDLE) & ~speaking & (confidence <= idle_threshold)
        fallback = (weak_complete | weak_idle) & torch.isfinite(scores[..., NONIDLE])
        state = torch.where(fallback, NONIDLE, state)
    elif finalize_mode == "raw":
        verdict = torch.where(
            scores[..., COMPLETE] > scores[..., INCOMPLETE], COMPLETE, INCOMPLETE
        )
        use_verdict = (previous == NONIDLE) & (state == IDLE)
        if allowed_next is not None:
            use_verdict = use_verdict & (
                torch.isfinite(scores[..., COMPLETE])
                | torch.isfinite(scores[..., INCOMPLETE])
            )
        state = torch.where(use_verdict, verdict, state)
        if raw_complete_threshold is not None:
            weak = (logits.argmax(-1) == COMPLETE) & (
                logits.float().softmax(-1)[..., COMPLETE] <= raw_complete_threshold
            )
            if allowed_next is not None:
                weak = weak & torch.isfinite(scores[..., NONIDLE])
            state = torch.where(weak & speaking & (state == COMPLETE), NONIDLE, state)
    else:
        raise ValueError("Unknown finalize mode")
    if force_first_nonidle:
        first_idle = (
            (previous < 0) & (state == IDLE) & torch.isfinite(scores[..., NONIDLE])
        )
        state = torch.where(first_idle, NONIDLE, state)
    return state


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
        if barge_in_threshold is not None:
            if self.intent_gate is None:
                raise ValueError("Streaming barge-in requires a version 2 intent head")
            self.intent_gate = decoder.intent_gate = IntentGate(
                getattr(decoder.model.config, "soulx_intent", None),
                self.intent_gate.accept,
                barge_in_threshold,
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
