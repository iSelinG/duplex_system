"""Score transforms and block-level decisions (S01-S07 + chapter-10 stages).

All functions are vectorised over a batch of blocks: ``raw`` is [N, 5] and
``previous`` is [N]. The legacy order is preserved when every optional stage is
disabled:  complete_bias -> fsm -> argmax -> verdict -> raw_gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .config import INDEX, STATES

IDLE, NONIDLE, COMPLETE, INCOMPLETE, BACKCHANNEL = range(5)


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


def allowed_state_mask(table, device=None):
    """Build a 5x5 whitelist from a JSON object keyed by canonical state names."""
    if not isinstance(table, dict) or set(table) != set(STATES):
        raise ValueError("FSM must define all five source states by name")
    rows = []
    for name in STATES:
        targets = table[name]
        if not isinstance(targets, list) or not targets or any(t not in STATES for t in targets):
            raise ValueError(f"Invalid allowed targets for {name}")
        rows.append(
            [t in targets for t in STATES]
        )
    return torch.tensor(rows, device=device, dtype=torch.bool)


def transition_logits(logits, previous, bias, nonidle_min_complete_prob, minimal_fsm, allowed_next=None):
    scores = biased_logits(logits, bias, nonidle_min_complete_prob)
    if allowed_next is not None:
        return scores.masked_fill(~allowed_next[previous.clamp_min(0)], -torch.inf)
    if minimal_fsm:
        scores = scores.clone()
        forbidden = (previous < 0) | (previous == IDLE) | (previous == COMPLETE)
        scores[..., COMPLETE].masked_fill_(forbidden, -torch.inf)
    return scores


def _cfg_get(cfg, *path, default=None):
    node = cfg
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def score_stage(
    raw,
    previous,
    cfg,
    *,
    speaking=None,
    allowed_next_override=None,
    minimal_override=None,
):
    """Apply S01-S04. Returns (scores, info) with the transform names used."""
    complete = _cfg_get(cfg, "score", "complete_bias", default={}) or {}
    bias = float(complete.get("value", 0.0)) if complete.get("enabled", True) else 0.0
    gate = _cfg_get(cfg, "score", "conditional_bias_gate", default={}) or {}
    gate_p = float(gate.get("min_raw_complete_prob", 0.0)) if gate.get("enabled") else 0.0
    scores = biased_logits(raw, bias, gate_p if bias > 0 else 0.0)

    fsm = _cfg_get(cfg, "score", "fsm", default={}) or {}
    minimal = (
        bool(_cfg_get(fsm, "minimal", "enabled", default=False))
        if minimal_override is None
        else bool(minimal_override)
    )
    table_cfg = fsm.get("table", {}) or {}
    allowed_next = allowed_next_override
    if allowed_next is None and table_cfg.get("enabled"):
        allowed_next = allowed_state_mask(
            table_cfg["allowed"],
            device=raw.device,
        )
    scores = transition_logits(scores, previous, 0.0, 0.0, minimal, allowed_next)
    return scores, {"allowed_next": allowed_next, "minimal": minimal, "bias": bias}


@dataclass
class BlockDecision:
    raw: torch.Tensor
    scores: torch.Tensor
    state: torch.Tensor
    raw_argmax: torch.Tensor
    masked_argmax: torch.Tensor
    mistake_len: torch.Tensor
    overrides: list = field(default_factory=list)

    def single(self, index=0):
        return {
            "raw_argmax": int(self.raw_argmax[index]),
            "masked_argmax": int(self.masked_argmax[index]),
            "state": int(self.state[index]),
            "overrides": self.overrides[index],
        }


def decide_block(
    raw,
    previous,
    cfg,
    *,
    speaking=False,
    mistake_len=None,
    text_evidence=False,
    allowed_next_override=None,
    minimal_override=None,
    raw_complete_threshold=None,
):
    """Turn raw logits into states, preserving the legacy order by default."""
    if raw.ndim != 2 or raw.shape[-1] != len(STATES):
        raise ValueError(f"Expected logits [N,{len(STATES)}], got {tuple(raw.shape)}")
    if previous is None:
        previous = raw.new_full((raw.shape[0],), -1, dtype=torch.long)
    previous = torch.as_tensor(previous, device=raw.device, dtype=torch.long).reshape(-1)
    speaking_t = torch.as_tensor(speaking, dtype=torch.bool, device=raw.device)
    if speaking_t.ndim == 0:
        speaking_t = speaking_t.expand(raw.shape[0])
    evidence_t = torch.as_tensor(text_evidence, dtype=torch.bool, device=raw.device)
    if evidence_t.ndim == 0:
        evidence_t = evidence_t.expand(raw.shape[0])

    scores, info = score_stage(
        raw,
        previous,
        cfg,
        speaking=speaking_t,
        allowed_next_override=allowed_next_override,
        minimal_override=minimal_override,
    )
    raw_argmax = raw.argmax(-1)
    masked_argmax = scores.argmax(-1)
    state = masked_argmax.clone()
    overrides = [[] for _ in range(raw.shape[0])]

    def mark(mask, name):
        for index in mask.nonzero(as_tuple=True)[0].tolist():
            overrides[index].append(name)

    verdict_cfg = _cfg_get(cfg, "block", "nonidle_to_idle_verdict", default={}) or {}
    if verdict_cfg.get("enabled", True):
        verdict = torch.where(scores[..., COMPLETE] > scores[..., INCOMPLETE], COMPLETE, INCOMPLETE)
        use_verdict = (previous == NONIDLE) & (state == IDLE)
        if info["allowed_next"] is not None:
            use_verdict = use_verdict & (
                torch.isfinite(scores[..., COMPLETE]) | torch.isfinite(scores[..., INCOMPLETE])
            )
        state = torch.where(use_verdict, verdict, state)
        mark(use_verdict, "nonidle_to_idle_verdict")

    mistake_cfg = _cfg_get(cfg, "block", "mistake_correction", default={}) or {}
    old_len = (
        torch.zeros(raw.shape[0], dtype=torch.long, device=raw.device)
        if mistake_len is None
        else torch.as_tensor(mistake_len, device=raw.device, dtype=torch.long).reshape(-1)
    )
    new_len = torch.where((state == NONIDLE) & ~evidence_t, old_len + 1, torch.zeros_like(old_len))
    if mistake_cfg.get("enabled"):
        triggers = mistake_cfg.get("triggers", ["nonidle_run"])
        if "nonidle_run" in triggers:
            forced = torch.where(scores[..., COMPLETE] > scores[..., INCOMPLETE], COMPLETE, INCOMPLETE)
            fired = new_len >= int(mistake_cfg.get("max_mistake_num", 3))
            state = torch.where(fired, forced, state)
            mark(fired, "mistake_correction")

    conf_cfg = _cfg_get(cfg, "score", "confidence_correction", default={}) or {}
    if conf_cfg.get("enabled"):
        confidence = scores.float().softmax(-1).gather(-1, state.unsqueeze(-1)).squeeze(-1)
        weak_complete = (
            (state == COMPLETE)
            & speaking_t
            & (confidence <= float(conf_cfg.get("complete_max_prob", 0.5)))
        ) if conf_cfg.get("apply_speaking", True) else torch.zeros_like(speaking_t)
        weak_idle = (
            (state == IDLE)
            & ~speaking_t
            & (confidence <= float(conf_cfg.get("idle_max_prob", 0.75)))
        ) if conf_cfg.get("apply_pre_speaking", True) else torch.zeros_like(speaking_t)
        fallback = (weak_complete | weak_idle) & torch.isfinite(scores[..., NONIDLE])
        state = torch.where(fallback, torch.full_like(state, NONIDLE), state)
        mark(fallback, "confidence_correction")

    raw_gate = _cfg_get(cfg, "block", "raw_complete_gate", default={}) or {}
    gate_enabled = bool(raw_gate.get("enabled")) or raw_complete_threshold is not None
    gate_max = (
        float(raw_complete_threshold)
        if raw_complete_threshold is not None
        else float(raw_gate.get("max_raw_complete_prob", 0.5))
    )
    if gate_enabled:
        if not 0 <= gate_max <= 1:
            raise ValueError("raw complete threshold must be in [0, 1]")
        weak = (raw.argmax(-1) == COMPLETE) & (
            raw.float().softmax(-1)[..., COMPLETE] <= gate_max
        )
        if raw_gate.get("requires_speaking", True):
            weak = weak & speaking_t
        if info["allowed_next"] is not None:
            weak = weak & torch.isfinite(scores[..., NONIDLE])
        demote = weak & (state == COMPLETE)
        state = torch.where(demote, torch.full_like(state, NONIDLE), state)
        mark(demote, "raw_complete_gate")

    first_cfg = _cfg_get(cfg, "block", "force_first_nonidle", default={}) or {}
    if first_cfg.get("enabled"):
        first_idle = (
            (previous < 0) & (state == IDLE) & torch.isfinite(scores[..., NONIDLE])
        )
        state = torch.where(first_idle, torch.full_like(state, NONIDLE), state)
        mark(first_idle, "force_first_nonidle")

    unknown_cfg = _cfg_get(cfg, "block", "unknown_state", default={}) or {}
    if unknown_cfg.get("enabled", True):
        reset_to = INDEX[unknown_cfg.get("reset_to", "idle")]
        bad = ~torch.isfinite(scores).any(-1)
        state = torch.where(bad, torch.full_like(state, reset_to), state)
        mark(bad, "unknown_state")

    return BlockDecision(raw, scores, state, raw_argmax, masked_argmax, new_len, overrides)


def next_states(
    logits,
    previous,
    complete_bias=0.0,
    nonidle_min_complete_prob=0.0,
    *,
    speaking=False,
    raw_complete_threshold=None,
    minimal_fsm=False,
    allowed_next=None,
    **kwargs,
):
    """Legacy-compatible wrapper used by the old tests and external callers."""
    if kwargs:
        raise TypeError(f"Unknown arguments: {sorted(kwargs)}")
    if logits.ndim != 2 or logits.shape[-1] != len(STATES):
        raise ValueError("Expected logits [N,5]")
    previous = torch.as_tensor(previous, device=logits.device, dtype=torch.long).reshape(-1)
    scores = transition_logits(logits, previous, complete_bias, nonidle_min_complete_prob, minimal_fsm, allowed_next)
    state = scores.argmax(-1)
    verdict = torch.where(scores[..., COMPLETE] > scores[..., INCOMPLETE], COMPLETE, INCOMPLETE)
    use_verdict = (previous == NONIDLE) & (state == IDLE)
    if allowed_next is not None:
        use_verdict = use_verdict & (
            torch.isfinite(scores[..., COMPLETE]) | torch.isfinite(scores[..., INCOMPLETE])
        )
    state = torch.where(use_verdict, verdict, state)
    if raw_complete_threshold is not None:
        if not 0 <= raw_complete_threshold <= 1:
            raise ValueError("raw_complete_threshold must be in [0, 1]")
        weak = (logits.argmax(-1) == COMPLETE) & (
            logits.float().softmax(-1)[..., COMPLETE] <= raw_complete_threshold
        )
        if allowed_next is not None:
            weak = weak & torch.isfinite(scores[..., NONIDLE])
        speaking_t = torch.as_tensor(speaking, dtype=torch.bool, device=logits.device)
        if speaking_t.ndim == 0:
            speaking_t = speaking_t.expand(state.shape[0])
        state = torch.where(weak & speaking_t & (state == COMPLETE), NONIDLE, state)
    return state
