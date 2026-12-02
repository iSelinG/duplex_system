"""Turn-policy configuration: defaults, presets, validation, fingerprint.

The defaults reproduce the pre-refactor v6 behaviour exactly. Presets map the
engineering mechanisms of chapter 10 (SoulX online service, official batch
evaluator, streaming runtime) onto the same switches.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

STATES = ("idle", "nonidle", "complete", "incomplete", "backchannel")
INDEX = {name: i for i, name in enumerate(STATES)}

# 对照 StreamingStateModel/StreamingStateModel/runtime/infer.py 中的
# _ALLOWED_NEXT_STATES：这里只把原始 token ID 换为本工程的五态字符串。
STREAMING_REFERENCE_FSM = {
    "idle": ["idle", "nonidle"],
    "nonidle": ["nonidle", "complete", "incomplete"],
    "complete": ["idle", "nonidle"],
    "incomplete": ["idle", "nonidle"],
    "backchannel": ["idle", "nonidle"],
}
OLD_FSM_TABLE = STREAMING_REFERENCE_FSM  # 旧配置和调用方的兼容名

# 本工程的扩展实验：在 Streaming 参考表上额外允许 nonidle -> backchannel。
FSM_5CLASS = {
    "idle": ["idle", "nonidle"],
    "nonidle": ["nonidle", "complete", "incomplete", "backchannel"],
    "complete": ["idle", "nonidle"],
    "incomplete": ["idle", "nonidle"],
    "backchannel": ["idle", "nonidle"],
}

DEFAULT = {
    "schema_version": 2,
    "runtime": {
        "score": {
            "complete_bias": {"enabled": True, "value": 0.0},
            "conditional_bias_gate": {
                "enabled": False,
                "min_raw_complete_prob": 0.0,
                "only_for_positive_bias": True,
            },
            "fsm": {
                "minimal": {"enabled": False},
                "table": {"enabled": False, "allowed": None},
            },
            "confidence_correction": {
                "enabled": False,
                "idle_max_prob": 0.75,
                "complete_max_prob": 0.5,
                "apply_pre_speaking": True,
                "apply_speaking": True,
            },
        },
        "block": {
            "argmax": {"enabled": True},
            "nonidle_to_idle_verdict": {
                "enabled": True,
                "tie_goes_to": "incomplete",
            },
            "mistake_correction": {
                "enabled": False,
                "max_mistake_num": 3,
                "triggers": ["nonidle_run"],
            },
            "raw_complete_gate": {
                "enabled": False,
                "max_raw_complete_prob": 0.5,
                "requires_speaking": True,
            },
            "force_first_nonidle": {"enabled": False},
            "unknown_state": {"enabled": True, "reset_to": "idle"},
        },
        "events": {
            "hold_ms": 0,
            "hold_scope": "round",
            "reset_on_candidate": False,
            "candidate": {"kind": "rising_edge_complete", "enabled": True},
            "pending": {
                "policy": "first_wins",
                "enabled": True,
                "emit_suppress_event": True,
            },
            "report": {"pending_complete_as_nonidle": True},
            "confirm": {"enabled": True, "at": "deadline", "deadline_inclusive": True},
            "cancel": {
                "on_speech_resume": {"enabled": True, "deadline_inclusive": True},
                "same_block_resume": {"enabled": True},
                "while_voiced": False,
            },
            "cancel_feedback": {"enabled": True, "state": "incomplete"},
            "rollback": {
                "enabled": True,
                "replay_tail_blocks": True,
                "rearm_previous_to_feedback": True,
            },
            "eof": {"drop_pending": True},
            "segment_reset": {"drop_pending": True},
            "incomplete_wait": {
                "enabled": False,
                "mode": "speak",
                "max_idle_blocks": 8,
                "event_name": None,
                "feedback_state": "none",
            },
            "force_idle_reset": {"enabled": False, "max_idle_blocks": 62},
            "backchannel": {
                "enabled": False,
                "reset_when_not_speaking": True,
                "wait_counter_set": 1,
            },
            "start_guard": {"enabled": False, "blocks": 1, "force_state": "nonidle"},
            "always_idle": {"enabled": False, "on": "vad_end"},
            "round_resume": {
                "enabled": False,
                "window_ms": 1000,
                "feedback": "incomplete",
            },
            "history_reset": {
                "enabled": False,
                "max_blocks": 200,
                "require_idle": True,
                "require_not_speaking": True,
                "require_not_waiting": True,
            },
            "far_field_reset": {
                "enabled": False,
                "rms_threshold": 0.02,
                "require_no_speech": True,
                "only_when_state": "nonidle",
            },
            "single_round": {
                "enabled": False,
                "reset_after": ["complete", "incomplete"],
            },
        },
        "segment": {
            "mode": "continuous",
            "round_end": None,
            "speaking_source": "vad",
            "reset_on_confirm": "auto",
            "warmup": {"enabled": True, "margin_ms": 32},
            "preroll_speaking_recompute": {"enabled": True},
            "vad": {
                "threshold": 0.5,
                "min_silence_ms": 500,
                "pre_roll_ms": 500,
            },
        },
        "safety": {
            "kv_reset": {
                "enabled": True,
                "on_length_mismatch": True,
                "on_empty_new_ids": True,
            },
            "audio_boundary": {"enabled": True, "min_new_tokens": 2},
        },
        "audio": {
            "io_fallback": {"enabled": True, "target_sr": 16000, "mono": True}
        },
    },
    "scoring": {
        "clock": "confirmed",
        "window_ms": [-150.0, 600.0],
        "event_offset_ms": 0.0,
        "pos_rule": "first_confirmed_event",
        "neg_rule": "any_confirmed_event",
        "forced_speak_counts_as_complete": False,
        "fault_tolerance": {"enabled": True, "on_error": "skip"},
        "bootstrap": {
            "draws": 2000,
            "seed": 42,
            "group_key": None,
            "ci_percentiles": [2.5, 97.5],
        },
        "evaluate_cli": {"event_tolerance_blocks": 2, "max_length": 2048},
    },
}

PRESETS = {
    # v7 reference: reproduces 90.2/4.8/5.0/45.8 with
    # bias 1.5, hold 400, window [-150, 800], silero-rounds, segment speaking.
    "v7": {
        "runtime": {
            "score": {
                "fsm": {
                    "minimal": {"enabled": False},
                    "table": {"enabled": True, "allowed": OLD_FSM_TABLE},
                },
                "confidence_correction": {"enabled": True},
            },
            "block": {
                "nonidle_to_idle_verdict": {"enabled": False},
                "raw_complete_gate": {"enabled": False},
            },
            "events": {
                "hold_ms": 400,
                "hold_scope": "posthoc",
                "cancel_feedback": {"enabled": True, "state": "none"},
            },
            "segment": {"mode": "silero_rounds", "speaking_source": "segment"},
        },
        "scoring": {"clock": "confirmed", "window_ms": [-150.0, 800.0]},
    },
    # 2026-12-01 upstream alignment preset: finalize=allowed + fsm_5class +
    # force_first_nonidle + cancel_while_voiced + posthoc hold + explicit round end.
    "upstream_261201": {
        "runtime": {
            "score": {
                "complete_bias": {"enabled": True, "value": 1.5},
                "conditional_bias_gate": {"enabled": False},
                "fsm": {"minimal": {"enabled": False}, "table": {"enabled": True, "allowed": FSM_5CLASS}},
                "confidence_correction": {
                    "enabled": True,
                    "complete_max_prob": 0.0,
                    "idle_max_prob": 0.75,
                },
            },
            "block": {
                "nonidle_to_idle_verdict": {"enabled": False},
                "raw_complete_gate": {"enabled": False},
                "force_first_nonidle": {"enabled": True},
            },
            "events": {
                "hold_ms": 240,
                "hold_scope": "posthoc",
                "cancel_feedback": {"enabled": True, "state": "none"},
                "cancel": {"while_voiced": True},
            },
            "segment": {
                "mode": "silero_rounds",
                "round_end": "explicit",
                "speaking_source": "segment",
            },
        },
        "scoring": {"clock": "confirmed", "window_ms": [-150.0, 800.0]},
    },
    # SoulX online turn-taking service (chapter 10.1).
    "soulx_online": {
        "runtime": {
            "block": {"mistake_correction": {"enabled": True, "max_mistake_num": 3}},
            "events": {
                "incomplete_wait": {"enabled": True, "mode": "speak", "max_idle_blocks": 8},
                "far_field_reset": {"enabled": True, "rms_threshold": 0.02},
                "history_reset": {"enabled": True, "max_blocks": 200},
                "backchannel": {"enabled": True},
            },
        }
    },
    # SoulX official batch evaluator (chapter 10.1.2).
    "soulx_official_eval": {
        "runtime": {
            "block": {"mistake_correction": {"enabled": True, "max_mistake_num": 5}},
            "events": {
                "single_round": {"enabled": True, "reset_after": ["complete", "incomplete"]},
            },
        },
        "scoring": {"fault_tolerance": {"enabled": True, "on_error": "skip"}},
    },
    # Standard streaming runtime (chapter 10.2).
    "streaming_rt": {
        "runtime": {
            "score": {
                "fsm": {"minimal": {"enabled": True}},
                "confidence_correction": {"enabled": True},
            },
            "events": {
                "incomplete_wait": {"enabled": True, "mode": "timeout", "max_idle_blocks": 12},
                "force_idle_reset": {"enabled": True, "max_idle_blocks": 62},
                "start_guard": {"enabled": True},
                "always_idle": {"enabled": True},
                "round_resume": {"enabled": False, "window_ms": 1000},
                "history_reset": {"enabled": False},
                "backchannel": {"enabled": False},
            },
            "safety": {
                "kv_reset": {"enabled": True},
                "audio_boundary": {"enabled": True},
            },
            "audio": {"io_fallback": {"enabled": True}},
        }
    },
}


def _merge(base, extra):
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_policy(path=None, preset=None, overrides=None):
    policy = copy.deepcopy(DEFAULT)
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        policy = _merge(policy, PRESETS[preset])
    if path:
        policy = _merge(policy, json.loads(Path(path).read_text()))
    if overrides:
        policy = _merge(policy, overrides)
    validate_policy(policy)
    return policy


def _get(policy, *path, default=None):
    node = policy
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _state(value, field):
    if value not in INDEX:
        raise ValueError(f"{field} must be one of {sorted(INDEX)}, got {value!r}")
    return INDEX[value]


def _number(value, field, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    if low is not None and value < low:
        raise ValueError(f"{field} must be >= {low}")
    if high is not None and value > high:
        raise ValueError(f"{field} must be <= {high}")
    return value


def validate_policy(policy):
    # 快照曾包含多个有名字却没有执行分支的开关。拒绝这些非默认值，避免 UI
    # 显示“已开启/已关闭”，实际推理结果却完全不变。
    def check_shape(node, template, path=""):
        if not isinstance(node, dict) or not isinstance(template, dict):
            return
        for key, value in node.items():
            if key.startswith("_"):
                continue
            field = f"{path}.{key}" if path else key
            if key not in template:
                raise ValueError(f"unknown policy field: {field}")
            if template[key] is not None:
                check_shape(value, template[key], field)

    check_shape(policy, DEFAULT)
    inactive_fields = (
        ("runtime", "score", "conditional_bias_gate", "only_for_positive_bias"),
        ("runtime", "block", "argmax", "enabled"),
        ("runtime", "block", "nonidle_to_idle_verdict", "tie_goes_to"),
        ("runtime", "events", "candidate", "kind"),
        ("runtime", "events", "candidate", "enabled"),
        ("runtime", "events", "pending", "policy"),
        ("runtime", "events", "pending", "enabled"),
        ("runtime", "events", "report", "pending_complete_as_nonidle"),
        ("runtime", "events", "confirm", "enabled"),
        ("runtime", "events", "confirm", "at"),
        ("runtime", "events", "confirm", "deadline_inclusive"),
        ("runtime", "events", "cancel", "on_speech_resume", "enabled"),
        ("runtime", "events", "cancel", "on_speech_resume", "deadline_inclusive"),
        ("runtime", "events", "cancel", "same_block_resume", "enabled"),
        ("runtime", "events", "cancel_feedback", "enabled"),
        ("runtime", "events", "rollback", "enabled"),
        ("runtime", "events", "rollback", "replay_tail_blocks"),
        ("runtime", "events", "rollback", "rearm_previous_to_feedback"),
        ("runtime", "events", "eof", "drop_pending"),
        ("runtime", "events", "segment_reset", "drop_pending"),
        ("runtime", "safety", "kv_reset", "enabled"),
        ("runtime", "safety", "kv_reset", "on_length_mismatch"),
        ("runtime", "safety", "kv_reset", "on_empty_new_ids"),
        ("runtime", "safety", "audio_boundary", "enabled"),
        ("runtime", "safety", "audio_boundary", "min_new_tokens"),
        ("runtime", "audio", "io_fallback", "enabled"),
        ("runtime", "audio", "io_fallback", "target_sr"),
        ("runtime", "audio", "io_fallback", "mono"),
    )
    for field in inactive_fields:
        actual = _get(policy, *field, default=_get(DEFAULT, *field))
        expected = _get(DEFAULT, *field)
        if actual != expected:
            raise ValueError(f"{'.'.join(field)} is fixed by the current runtime, not an active strategy")
    if policy.get("schema_version") != 2:
        raise ValueError("schema_version must be 2")
    score = _get(policy, "runtime", "score", default={})
    block = _get(policy, "runtime", "block", default={})
    events = _get(policy, "runtime", "events", default={})
    segment = _get(policy, "runtime", "segment", default={})
    scoring = policy.get("scoring", {}) or {}

    _number(_get(score, "complete_bias", "value", default=0.0), "complete_bias.value")
    gate = _get(score, "conditional_bias_gate", default={}) or {}
    _number(gate.get("min_raw_complete_prob", 0.0), "min_raw_complete_prob", 0, 1)
    conf = _get(score, "confidence_correction", default={}) or {}
    _number(conf.get("idle_max_prob", 0.75), "idle_max_prob", 0, 1)
    _number(conf.get("complete_max_prob", 0.5), "complete_max_prob", 0, 1)
    fsm = _get(score, "fsm", default={}) or {}
    minimal = _get(fsm, "minimal", default={}) or {}
    table = _get(fsm, "table", default={}) or {}
    if minimal.get("enabled") and table.get("enabled"):
        raise ValueError("fsm.minimal and fsm.table are mutually exclusive")
    if table.get("enabled"):
        allowed = table.get("allowed")
        if not isinstance(allowed, dict) or set(allowed) != set(STATES):
            raise ValueError("fsm.table.allowed must define all five source states")
        for source, targets in allowed.items():
            if not targets or any(t not in INDEX for t in targets):
                raise ValueError(f"invalid fsm targets for {source}")

    _number(_get(block, "raw_complete_gate", "max_raw_complete_prob", default=0.5),
            "raw_complete_gate.max_raw_complete_prob", 0, 1)
    _number(_get(block, "mistake_correction", "max_mistake_num", default=3),
            "mistake_correction.max_mistake_num", 1)
    if not isinstance(_get(block, "force_first_nonidle", "enabled", default=False), bool):
        raise ValueError("force_first_nonidle.enabled must be boolean")
    _state(_get(block, "unknown_state", "reset_to", default="idle"), "unknown_state.reset_to")

    hold = events.get("hold_ms", 0)
    if type(hold) is not int or hold < 0:
        raise ValueError("hold_ms must be a nonnegative integer")
    if not isinstance(_get(events, "cancel", "while_voiced", default=False), bool):
        raise ValueError("cancel.while_voiced must be boolean")
    if events.get("hold_scope", "round") not in ("round", "posthoc"):
        raise ValueError("hold_scope must be round or posthoc")
    feedback = _get(events, "cancel_feedback", "state", default="incomplete")
    if feedback not in ("incomplete", "nonidle", "none"):
        raise ValueError("cancel_feedback.state must be incomplete, nonidle or none")
    if events.get("hold_scope") == "posthoc" and feedback != "none":
        raise ValueError("posthoc hold requires cancel_feedback=none")

    wait = _get(events, "incomplete_wait", default={}) or {}
    if wait.get("mode") not in (None, "speak", "timeout"):
        raise ValueError("incomplete_wait.mode must be speak or timeout")
    _number(wait.get("max_idle_blocks", 8), "incomplete_wait.max_idle_blocks", 1)
    if wait.get("feedback_state", "none") not in ("none", "complete", "incomplete", "nonidle"):
        raise ValueError("incomplete_wait.feedback_state invalid")
    _number(_get(events, "force_idle_reset", "max_idle_blocks", default=62),
            "force_idle_reset.max_idle_blocks", 1)
    _number(_get(events, "history_reset", "max_blocks", default=200),
            "history_reset.max_blocks", 1)
    _number(_get(events, "far_field_reset", "rms_threshold", default=0.02),
            "far_field_reset.rms_threshold", 0)
    _number(_get(events, "round_resume", "window_ms", default=1000),
            "round_resume.window_ms", 0)
    _number(_get(events, "start_guard", "blocks", default=1), "start_guard.blocks", 1)
    _state(_get(events, "start_guard", "force_state", default="nonidle"),
           "start_guard.force_state")

    if segment.get("mode") not in ("continuous", "silero_start", "silero_rounds"):
        raise ValueError("segment.mode invalid")
    if segment.get("speaking_source") not in ("vad", "segment"):
        raise ValueError("segment.speaking_source invalid")
    if segment.get("round_end") not in (None, "silero", "explicit"):
        raise ValueError("segment.round_end invalid")
    if segment.get("reset_on_confirm") not in ("auto", True, False):
        raise ValueError("segment.reset_on_confirm invalid")
    vad = _get(segment, "vad", default={}) or {}
    _number(vad.get("threshold", 0.5), "vad.threshold", 0, 1)
    _number(vad.get("min_silence_ms", 500), "vad.min_silence_ms", 0)
    _number(vad.get("pre_roll_ms", 500), "vad.pre_roll_ms", 0)
    _number(_get(segment, "warmup", "margin_ms", default=32), "warmup.margin_ms", 0)

    window = scoring.get("window_ms", [-150.0, 600.0])
    if not (isinstance(window, (list, tuple)) and len(window) == 2):
        raise ValueError("scoring.window_ms must be [low, high]")
    _number(window[0], "window_ms.low")
    _number(window[1], "window_ms.high")
    if window[0] > window[1]:
        raise ValueError("window_ms.low must be <= high")
    if scoring.get("clock") not in ("event", "deadline", "confirmed"):
        raise ValueError("scoring.clock invalid")
    boot = scoring.get("bootstrap", {}) or {}
    if not isinstance(boot.get("draws", 2000), int) or boot.get("draws", 2000) < 1:
        raise ValueError("bootstrap.draws must be a positive integer")
    return policy


def describe(policy):
    runtime = policy["runtime"]
    return {
        "hold_ms": runtime["events"]["hold_ms"],
        "hold_scope": runtime["events"]["hold_scope"],
        "bias": runtime["score"]["complete_bias"]["value"],
        "bias_gate": runtime["score"]["conditional_bias_gate"]["enabled"],
        "fsm": (
            "table"
            if runtime["score"]["fsm"]["table"]["enabled"]
            else ("minimal" if runtime["score"]["fsm"]["minimal"]["enabled"] else "none")
        ),
        "confidence": runtime["score"]["confidence_correction"]["enabled"],
        "verdict": runtime["block"]["nonidle_to_idle_verdict"]["enabled"],
        "raw_gate": runtime["block"]["raw_complete_gate"]["enabled"],
        "mistake": runtime["block"]["mistake_correction"]["enabled"],
        "segment": runtime["segment"]["mode"],
        "speaking": runtime["segment"]["speaking_source"],
        "clock": policy["scoring"]["clock"],
        "window": policy["scoring"]["window_ms"],
        "strategies": sorted(
            name
            for name, cfg in runtime["events"].items()
            if isinstance(cfg, dict) and cfg.get("enabled") and name not in ("candidate", "confirm")
        ),
    }


def fingerprint(policy):
    canonical = json.dumps(policy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def legacy_policy(complete_bias=0.0, gate=0.0, raw_complete_threshold=None, minimal_fsm=False):
    """Build a policy that reproduces the pre-refactor NativeBlockDecoder kwargs."""
    policy = copy.deepcopy(DEFAULT)
    policy["runtime"]["score"]["complete_bias"]["value"] = float(complete_bias)
    policy["runtime"]["score"]["conditional_bias_gate"]["enabled"] = bool(gate > 0)
    policy["runtime"]["score"]["conditional_bias_gate"]["min_raw_complete_prob"] = float(gate)
    policy["runtime"]["score"]["fsm"]["minimal"]["enabled"] = bool(minimal_fsm)
    if raw_complete_threshold is not None:
        policy["runtime"]["block"]["raw_complete_gate"]["enabled"] = True
        policy["runtime"]["block"]["raw_complete_gate"]["max_raw_complete_prob"] = float(
            raw_complete_threshold
        )
    return validate_policy(policy)
