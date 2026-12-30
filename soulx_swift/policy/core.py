"""State decisions and causal product events for the 160 ms backends."""

import math

import torch

from .config import Confirmation
from ..data import STATES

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

    def __init__(self, intent, accept=None, barge=None, *, mode="1"):
        self.accept, self.barge = intent_thresholds(intent, accept, barge)
        if self.barge is not None and (intent or {}).get("version") != 2:
            raise ValueError("Streaming barge-in requires a version 2 intent head")
        self.mode = mode
        if mode != "1" and self.barge is None:
            raise ValueError("连续确认需要开启话权门控")
        self.rules = tuple(Confirmation(mode, t) if t is not None else None
                           for t in (self.barge, self.accept))
        self.reset()

    def reset(self, *, held=False):
        self.age = 0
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
        # 预热与回滚只解析完整态，不能累计插话证据。
        rule = self.rules[int(complete)]
        self.age, hit = rule.advance(self.age, prob, self.eligible)
        accepted = owned or hit or (not live and complete and bool(prob >= self.accept))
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
