"""Event layer: candidate / hold / confirm / cancel / rollback + chapter-10 policies.

``EventStream`` is a drop-in replacement for the legacy ``turns.StateStream``.
With the default policy it behaves exactly like v6. Every additional strategy is
gated by ``policy['runtime']['events']`` and reports a notice so traces and
evaluation can attribute the decision.
"""

from __future__ import annotations

import math

import torch

from .config import DEFAULT, INDEX, STATES, validate_policy
from .core import COMPLETE, IDLE, INCOMPLETE, NONIDLE, BACKCHANNEL


def _cfg(policy, *path, default=None):
    node = policy
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


class EventStream:
    def __init__(
        self,
        hold_ms=0,
        reset_decoder=None,
        *,
        decoder=None,
        cancel_feedback=None,
        on_transition=None,
        reset_on_confirm=False,
        speaking_source=None,
        hold_scope=None,
        reset_on_candidate=None,
        policy=None,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"Unknown arguments: {sorted(kwargs)}")
        self.policy = policy or DEFAULT
        validate_policy(self.policy)
        events = self.policy["runtime"]["events"]
        segment = self.policy["runtime"]["segment"]
        if hold_scope is None:
            hold_scope = events.get("hold_scope", "round")
        if reset_on_candidate is None:
            reset_on_candidate = bool(events.get("reset_on_candidate", False))
        if speaking_source is None:
            speaking_source = segment.get("speaking_source", "vad")
        if type(hold_ms) is not int or hold_ms < 0:
            raise ValueError("hold_ms must be a nonnegative integer")
        if speaking_source not in ("vad", "segment"):
            raise ValueError("Unknown speaking source")
        if hold_scope not in ("round", "posthoc"):
            raise ValueError("Unknown hold scope")
        self.posthoc = hold_scope == "posthoc"
        self.cancel_while_voiced = bool(
            _cfg(events, "cancel", "while_voiced", default=False)
        )
        if reset_on_candidate and not self.posthoc:
            raise ValueError("Candidate reset requires a post-hoc hold")
        self.reset_on_candidate = reset_on_candidate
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
            if decoder is None:
                cancel_feedback = "none"
            else:
                cancel_feedback = _cfg(events, "cancel_feedback", "state", default=None)
                if cancel_feedback is None:
                    cancel_feedback = "incomplete" if not self.posthoc else "none"
        if self.posthoc and cancel_feedback != "none":
            raise ValueError("Post-hoc hold requires cancel_feedback=none")
        if cancel_feedback not in ("incomplete", "nonidle", "none"):
            raise ValueError("Unknown cancel_feedback")
        if cancel_feedback != "none" and decoder is None:
            raise ValueError("Cancel feedback requires a bound decoder")
        self.decoder = decoder
        self.cancel_state = {
            "incomplete": INCOMPLETE,
            "nonidle": NONIDLE,
            "none": None,
        }[cancel_feedback]
        self.reset_decoder = decoder.start_segment if decoder is not None else reset_decoder
        self.on_transition = on_transition
        self.segment_active = False
        self.notices = []
        self._clear_pending()
        self._reset_counters()

    # ------------------------------------------------------------------ state
    def _reset_counters(self):
        self.idle_run = 0
        self.waiting = False
        self.wait_idle = 0
        self.blocks_since_reset = 0
        self.blocks_since_start = 0
        self.all_idle = True
        self.blocks_in_segment = 0
        self.resume_checkpoint = None
        self.resume_tail = []
        self.resume_deadline = None

    def _clear_pending(self):
        self.pending = None
        self._checkpoint = None
        self._tail = []

    def _notice(self, kind, at_ms, reason=None, **detail):
        self.notices.append({"kind": kind, "at_ms": at_ms, "reason": reason, **detail})

    def pop_notices(self):
        out, self.notices = self.notices, []
        return out

    def _hard_reset(self, reason, at_ms, *, reset_decoder=True):
        if reset_decoder and self.reset_decoder is not None:
            self.reset_decoder()
        self.previous = None
        self.run_confirmed = False
        self.blocks_since_reset = 0
        self._clear_pending()
        self._notice("reset", at_ms, reason)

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
        self.now_ms = max(self.now_ms, start_ms) if self.posthoc else start_ms
        self.previous = None
        if not self.posthoc:
            self.last_resume_ms = None
        self.block_index = 0
        self.run_confirmed = False
        self.blocks_since_start = 0
        self.blocks_in_segment = 0
        self.all_idle = True
        self._reset_counters()
        self.pending = None

    # ------------------------------------------------------------------ events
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
        if self._checkpoint is not None:
            self.decoder.restore_feedback(self._checkpoint, self.cancel_state)
            replayed = [
                self.decoder.push(pair, speaking=speaking)[0]
                for pair, speaking in self._tail
            ]
            self.previous = self.cancel_state
            self.run_confirmed = False
            if self.on_transition is not None:
                detail = {
                    "feedback_state_id": self.cancel_state,
                    "kv_prefix_tokens": int(self._checkpoint[0]),
                    "replayed_state_ids": torch.cat(replayed).tolist() if replayed else [],
                    "replayed_blocks": len(replayed),
                }
        self._record("cancel", self.pending, now_ms, reason, **detail)
        self._clear_pending()

    @property
    def deadline_ms(self):
        return None if self.pending is None else self.pending["available_ms"] + self.hold_ms

    def advance(self, now_ms, *, speech_resumed=False):
        """Call on causal speech onset or timer. Speech at the deadline can cancel."""
        if not self.segment_active and not self.posthoc:
            raise ValueError("Call start_segment before processing audio")
        if not math.isfinite(now_ms) or now_ms < self.now_ms:
            raise ValueError("Expected a monotonic input-audio clock")
        self.now_ms = now_ms
        if speech_resumed:
            self.last_resume_ms = now_ms
        resume = _cfg(self.policy, "runtime", "events", "round_resume", default={}) or {}
        if (
            resume.get("enabled")
            and self.resume_checkpoint is not None
            and speech_resumed
            and now_ms <= self.resume_deadline
        ):
            self._restore_round(now_ms, resume.get("feedback", "incomplete"))
            return []
        deadline = self.deadline_ms
        if deadline is None:
            return []
        if speech_resumed and now_ms <= deadline:
            self._cancel(now_ms)
        elif now_ms >= deadline:
            event = dict(self.pending, deadline_ms=deadline, confirmed_ms=now_ms)
            self._record("confirm", self.pending, now_ms)
            if resume.get("enabled") and self._checkpoint is not None:
                self.resume_checkpoint = self._checkpoint
                self.resume_tail = list(self._tail)
                self.resume_deadline = now_ms + float(resume.get("window_ms", 1000))
            self._clear_pending()
            if self.segment_active and event.get("round_index", self.round_index) == self.round_index:
                self.run_confirmed = self.previous == COMPLETE
            if self.reset_on_confirm and not self.posthoc:
                self.end_segment(reason="confirmed")
            return [event]
        return []

    def _restore_round(self, now_ms, feedback):
        state = {"incomplete": INCOMPLETE, "nonidle": NONIDLE, "complete": COMPLETE}.get(feedback)
        tail = self.resume_tail
        checkpoint = self.resume_checkpoint
        self.resume_checkpoint = None
        self.resume_tail = []
        self.resume_deadline = None
        if state is not None:
            self.decoder.restore_feedback(checkpoint, state)
            replayed = [self.decoder.push(pair, speaking=speaking)[0] for pair, speaking in tail]
            self.previous = state
        else:
            replayed = []
        self.run_confirmed = False
        self._notice(
            "round_resume",
            now_ms,
            "speech_resumed_after_confirm",
            feedback_state_id=state,
            replayed_state_ids=torch.cat(replayed).tolist() if replayed else [],
        )

    def accept_vad(self, mark, *, start_on_silero=False, end_on_silence=False):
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
            always = _cfg(self.policy, "runtime", "events", "always_idle", default={}) or {}
            if always.get("enabled") and self.all_idle:
                self.end_segment(reason="always_idle")
            else:
                self.end_segment(reason="vad_end")
        return opened, events

    @property
    def speaking(self):
        return self.voiced if self.speaking_source == "vad" else self.segment_active

    def observe(self, state_id, available_ms, *, warmup=False, rms=None):
        if self.decoder is not None:
            raise ValueError("Use push(audio_ids, available_ms) with a bound decoder")
        if not self.segment_active:
            raise ValueError("Call start_segment before processing blocks")
        events = self.advance(available_ms)
        return self._observe(state_id, available_ms, warmup, events, rms=rms)

    def push(self, audio_ids, available_ms, *, warmup=False, speaking=None, rms=None):
        if self.decoder is None:
            raise ValueError("push requires a bound decoder")
        events = self.advance(available_ms)
        if not self.segment_active:
            return None, None, IDLE, events
        if speaking is None:
            speaking = self.speaking
        guard = _cfg(self.policy, "runtime", "events", "start_guard", default={}) or {}
        force_if = force_to = None
        if guard.get("enabled") and self.blocks_since_start < int(guard.get("blocks", 1)):
            force_if = IDLE
            force_to = INDEX[guard.get("force_state", "nonidle")]
        try:
            state, raw = self.decoder.push(
                audio_ids,
                speaking=speaking,
                force_if_state=force_if,
                force_to=force_to,
            )
        except TypeError as exc:
            if "keyword" not in str(exc):
                raise
            state, raw = self.decoder.push(audio_ids, speaking=speaking)
        if force_if is not None and int(state) == force_to:
            self._notice("start_guard", available_ms, "forced", from_state=STATES[force_if], to_state=STATES[force_to])
        if self._checkpoint is not None:
            self._tail.append((audio_ids.detach().clone(), speaking))
        reported, events = self._observe(int(state), available_ms, warmup, events, rms=rms)
        return state, raw, reported, events

    def _observe(self, state_id, available_ms, warmup, events, rms=None):
        if state_id not in range(len(STATES)):
            raise ValueError("Invalid state index")
        event_ms = self.start_ms + self.block_index * 160 + 40
        if warmup:
            self.block_index += 1
            return state_id, events
        previous = self.previous
        self.previous = state_id
        self.blocks_since_start += 1
        self.blocks_in_segment += 1
        self.blocks_since_reset += 1
        self.all_idle = self.all_idle and state_id == IDLE
        self.idle_run = self.idle_run + 1 if state_id == IDLE else 0

        state_id = self._apply_wait_and_reset(state_id, available_ms, rms)
        if state_id == COMPLETE:
            if previous != COMPLETE:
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
                    if _cfg(self.policy, "runtime", "events", "pending", "emit_suppress_event", default=True):
                        self._record("suppress", candidate, available_ms, "earlier_candidate_pending")
                else:
                    self.pending = candidate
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
            if _cfg(self.policy, "runtime", "events", "single_round", "enabled", default=False):
                after = _cfg(
                    self.policy, "runtime", "events", "single_round", "reset_after", default=[]
                )
                self._single_round_after = after
            else:
                self._single_round_after = []
        else:
            self.run_confirmed = False
        if state_id == BACKCHANNEL:
            self._handle_backchannel(available_ms)
        self.block_index += 1
        events.extend(self.advance(available_ms))
        if getattr(self, "_single_round_after", None) and state_id in [
            INDEX[name] for name in self._single_round_after
        ]:
            self.end_segment(reason="single_round")
        reported = NONIDLE if state_id == COMPLETE and not self.run_confirmed else state_id
        if self.reset_on_candidate and state_id == COMPLETE:
            self.end_segment(reason="model_complete")
        return reported, events

    # ------------------------------------------------------- chapter-10 hooks
    def _apply_wait_and_reset(self, state_id, at_ms, rms):
        events_cfg = self.policy["runtime"]["events"]
        wait = events_cfg.get("incomplete_wait", {}) or {}
        back = events_cfg.get("backchannel", {}) or {}
        if state_id == INCOMPLETE and wait.get("enabled"):
            self.waiting = True
            self.wait_idle = 0
        elif self.waiting:
            if state_id == IDLE:
                self.wait_idle += 1
            elif state_id == BACKCHANNEL and back.get("enabled"):
                self.wait_idle = max(self.wait_idle, int(back.get("wait_counter_set", 1)))
            else:
                self.waiting = False
                self.wait_idle = 0
        if wait.get("enabled") and self.waiting and self.wait_idle >= int(wait.get("max_idle_blocks", 8)):
            mode = wait.get("mode", "speak")
            name = wait.get("event_name") or ("speak" if mode == "speak" else "wait_timeout")
            event = {
                "kind": name,
                "block_index": self.block_index,
                "event_ms": at_ms,
                "available_ms": at_ms,
                "deadline_ms": at_ms,
                "confirmed_ms": at_ms,
                "forced": True,
            }
            self._notice(name, at_ms, "incomplete_wait", idle_blocks=self.wait_idle)
            if name in ("speak", "complete") and _cfg(self.policy, "scoring", "forced_speak_counts_as_complete", default=False):
                self._record("confirm", event, at_ms, "forced_speak")
            self.waiting = False
            self.wait_idle = 0
            if wait.get("feedback_state", "none") != "none" and self.decoder is not None:
                self.decoder.previous = self.decoder.previous.new_full(
                    (1,), INDEX[wait["feedback_state"]]
                )
                self.decoder.history = self.decoder.state_ids[self.decoder.previous, None]
        force = events_cfg.get("force_idle_reset", {}) or {}
        if force.get("enabled") and self.idle_run >= int(force.get("max_idle_blocks", 62)):
            self._hard_reset("force_idle", at_ms)
        hist = events_cfg.get("history_reset", {}) or {}
        if (
            hist.get("enabled")
            and self.blocks_since_reset >= int(hist.get("max_blocks", 200))
            and (not hist.get("require_idle", True) or state_id == IDLE)
            and (not hist.get("require_not_speaking", True) or not self.speaking)
            and (not hist.get("require_not_waiting", True) or not self.waiting)
        ):
            self._hard_reset("history", at_ms)
        far = events_cfg.get("far_field_reset", {}) or {}
        if (
            far.get("enabled")
            and rms is not None
            and rms < float(far.get("rms_threshold", 0.02))
            and (not far.get("require_no_speech", True) or not self.voiced)
            and state_id == INDEX[far.get("only_when_state", "nonidle")]
        ):
            self._hard_reset("far_field", at_ms)
            state_id = IDLE
        return state_id

    def _handle_backchannel(self, at_ms):
        cfg = _cfg(self.policy, "runtime", "events", "backchannel", default={}) or {}
        if not cfg.get("enabled"):
            return
        if cfg.get("reset_when_not_speaking", True) and not self.speaking:
            self._hard_reset("backchannel", at_ms)

    def end_segment(self, *, reason="segment_end"):
        if not self.posthoc or reason == "eof":
            if self.pending is not None:
                self._record("drop", self.pending, self.now_ms, reason)
            self._clear_pending()
        was_active = self.segment_active
        self.segment_active = False
        self.end_reason = reason
        if (
            was_active
            and (self.reset_on_confirm or self.posthoc)
            and self.reset_decoder is not None
        ):
            self.reset_decoder()
