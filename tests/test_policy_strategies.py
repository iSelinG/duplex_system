"""Smoke tests for every chapter-10 strategy and the legacy order."""

import torch

from soulx_swift.policy.config import load_policy
from soulx_swift.policy.core import decide_block
from soulx_swift.policy.events import EventStream

IDLE, NONIDLE, COMPLETE, INCOMPLETE, BACKCHANNEL = range(5)


class ScriptedDecoder:
    def __init__(self, states):
        self.script = list(states)
        self.index = 0
        self.previous = -1
        self.history = None
        self.cache = None
        self.state_ids = torch.arange(5)

    def start_segment(self, header=None):
        self.previous = -1
        self.history = header
        self.cache = None

    def push(self, audio_ids, *, speaking=False, force_if_state=None, force_to=None):
        value = self.script[self.index] if self.index < len(self.script) else IDLE
        self.index += 1
        state = torch.tensor([value])
        if force_if_state is not None and int(state) == force_if_state:
            state = torch.full_like(state, force_to)
        self.previous = int(state)
        raw = torch.full((1, 5), -5.0)
        raw[0, int(state)] = 5.0
        return state, raw

    def feedback_checkpoint(self):
        return (0, None)

    def restore_feedback(self, checkpoint, state_id):
        self.previous = state_id


def make_policy(path, value):
    policy = load_policy()
    node = policy
    for key in path[:-1]:
        node = node[key]
    if isinstance(node[path[-1]], dict):
        node[path[-1]].update(value)
    else:
        node[path[-1]] = value
    return policy


def run_blocks(policy, states, times=None, rms=None, hold=0):
    decoder = ScriptedDecoder(states)
    stream = EventStream(hold, decoder=decoder, policy=policy)
    stream.start_segment()
    notices, events = [], []
    for i, state in enumerate(states):
        at = 200 + 160 * i
        _, _, _, confirmed = stream.push(
            torch.zeros(1, 2, dtype=torch.long), at, rms=rms
        )
        events.extend(confirmed)
        notices.extend(stream.pop_notices())
    return stream, notices, events


def test_incomplete_wait_speak_and_timeout():
    policy = make_policy(
        ("runtime", "events", "incomplete_wait"),
        {"enabled": True, "mode": "speak", "max_idle_blocks": 2},
    )
    _, notices, _ = run_blocks(policy, [INCOMPLETE, IDLE, IDLE])
    assert any(n["kind"] == "speak" for n in notices)

    policy = make_policy(
        ("runtime", "events", "incomplete_wait"),
        {"enabled": True, "mode": "timeout", "max_idle_blocks": 2},
    )
    _, notices, _ = run_blocks(policy, [INCOMPLETE, IDLE, IDLE])
    assert any(n["kind"] == "wait_timeout" for n in notices)


def test_incomplete_wait_cancelled_by_speech():
    policy = make_policy(
        ("runtime", "events", "incomplete_wait"),
        {"enabled": True, "mode": "speak", "max_idle_blocks": 2},
    )
    _, notices, _ = run_blocks(policy, [INCOMPLETE, IDLE, NONIDLE, IDLE])
    assert not any(n["kind"] == "speak" for n in notices)


def test_force_idle_reset():
    policy = make_policy(
        ("runtime", "events", "force_idle_reset"),
        {"enabled": True, "max_idle_blocks": 2},
    )
    _, notices, _ = run_blocks(policy, [IDLE, IDLE])
    assert any(n["kind"] == "reset" and n["reason"] == "force_idle" for n in notices)


def test_history_reset():
    policy = make_policy(
        ("runtime", "events", "history_reset"),
        {"enabled": True, "max_blocks": 2},
    )
    _, notices, _ = run_blocks(policy, [IDLE, IDLE])
    assert any(n["kind"] == "reset" and n["reason"] == "history" for n in notices)


def test_backchannel_reset_when_not_speaking():
    policy = make_policy(("runtime", "events", "backchannel"), {"enabled": True})
    _, notices, _ = run_blocks(policy, [BACKCHANNEL])
    assert any(n["kind"] == "reset" and n["reason"] == "backchannel" for n in notices)


def test_far_field_reset():
    policy = make_policy(
        ("runtime", "events", "far_field_reset"),
        {"enabled": True, "rms_threshold": 0.02},
    )
    _, notices, _ = run_blocks(policy, [NONIDLE], rms=0.001)
    assert any(n["kind"] == "reset" and n["reason"] == "far_field" for n in notices)


def test_start_guard_forces_nonidle():
    policy = make_policy(
        ("runtime", "events", "start_guard"),
        {"enabled": True, "blocks": 1, "force_state": "nonidle"},
    )
    decoder = ScriptedDecoder([IDLE])
    stream = EventStream(0, decoder=decoder, policy=policy)
    stream.start_segment()
    state, _, reported, _ = stream.push(torch.zeros(1, 2, dtype=torch.long), 200)
    assert int(state) == NONIDLE and reported == NONIDLE
    assert any(n["kind"] == "start_guard" for n in stream.pop_notices())


def test_always_idle_ends_segment():
    policy = make_policy(("runtime", "events", "always_idle"), {"enabled": True})
    decoder = ScriptedDecoder([IDLE])
    stream = EventStream(0, decoder=decoder, policy=policy)
    stream.start_segment()
    stream.push(torch.zeros(1, 2, dtype=torch.long), 200)
    stream.accept_vad(
        {
            "frame_end_ms": 360,
            "voiced": False,
            "speech_resumed": False,
            "end": True,
            "start_ms": None,
        },
        end_on_silence=True,
    )
    assert stream.end_reason == "always_idle"


def test_single_round_resets_after_complete():
    policy = make_policy(
        ("runtime", "events", "single_round"),
        {"enabled": True, "reset_after": ["complete"]},
    )
    _, _, events = run_blocks(policy, [COMPLETE])
    assert events and "confirmed_ms" in events[0]


def test_round_resume_restores_incomplete():
    policy = make_policy(
        ("runtime", "events", "round_resume"),
        {"enabled": True, "window_ms": 1000},
    )
    decoder = ScriptedDecoder([COMPLETE])
    stream = EventStream(400, decoder=decoder, policy=policy)
    stream.start_segment()
    stream.push(torch.zeros(1, 2, dtype=torch.long), 200)
    confirmed = stream.advance(600)
    assert confirmed and "confirmed_ms" in confirmed[0]
    stream.advance(800, speech_resumed=True)
    assert any(n["kind"] == "round_resume" for n in stream.pop_notices())


def test_mistake_correction_nonidle_run():
    policy = make_policy(
        ("runtime", "block", "mistake_correction"),
        {"enabled": True, "max_mistake_num": 2},
    )
    raw = torch.tensor([[0.0, 10.0, 6.0, 5.0, 0.0]])
    prev = torch.tensor([NONIDLE])
    length = torch.zeros(1, dtype=torch.long)
    first = decide_block(raw, prev, policy["runtime"], mistake_len=length)
    assert int(first.state) == NONIDLE and not first.overrides[0]
    second = decide_block(raw, prev, policy["runtime"], mistake_len=first.mistake_len)
    assert int(second.state) == COMPLETE
    assert "mistake_correction" in second.overrides[0]


def test_confidence_correction_both_phases():
    policy = make_policy(
        ("runtime", "score", "confidence_correction"), {"enabled": True}
    )
    weak_complete = torch.tensor([[9.0, 9.0, 10.0, 9.0, 9.0]])
    decision = decide_block(
        weak_complete, torch.tensor([NONIDLE]), policy["runtime"], speaking=True
    )
    assert int(decision.state) == NONIDLE
    assert "confidence_correction" in decision.overrides[0]
    weak_idle = torch.tensor([[10.0, 9.0, 9.0, 9.0, 9.0]])
    decision = decide_block(
        weak_idle, torch.tensor([COMPLETE]), policy["runtime"], speaking=False
    )
    assert int(decision.state) == NONIDLE


def test_minimal_fsm_only_blocks_early_complete():
    policy = make_policy(
        ("runtime", "score", "fsm"),
        {"minimal": {"enabled": True}},
    )
    raw = torch.tensor([[0.0, 1.0, 9.0, 0.0, 2.0]])
    decision = decide_block(raw, torch.tensor([IDLE]), policy["runtime"])
    assert not torch.isfinite(decision.scores[0, COMPLETE])
    assert torch.isfinite(decision.scores[0, BACKCHANNEL])


def test_conditional_bias_gate():
    policy = make_policy(
        ("runtime", "score", "complete_bias"), {"enabled": True, "value": 1.5}
    )
    policy["runtime"]["score"]["conditional_bias_gate"].update(
        {"enabled": True, "min_raw_complete_prob": 0.6}
    )
    raw = torch.tensor([[0.0, 10.0, 6.0, 0.0, 0.0]])
    decision = decide_block(raw, torch.tensor([NONIDLE]), policy["runtime"])
    assert int(decision.state) == NONIDLE  # gate blocks the promotion
    raw = torch.tensor([[0.0, 10.0, 9.9, 0.0, 0.0]])
    policy["runtime"]["score"]["conditional_bias_gate"]["min_raw_complete_prob"] = 0.3
    decision = decide_block(raw, torch.tensor([NONIDLE]), policy["runtime"])
    assert int(decision.state) == COMPLETE


def test_unknown_state_resets_to_idle():
    raw = torch.full((1, 5), float("-inf"))
    decision = decide_block(raw, torch.tensor([NONIDLE]), load_policy()["runtime"])
    assert int(decision.state) == IDLE
    assert "unknown_state" in decision.overrides[0]


def test_force_first_nonidle():
    policy = make_policy(
        ("runtime", "block", "force_first_nonidle"), {"enabled": True}
    )
    raw = torch.tensor([[10.0, 9.0, 0.0, 0.0, 0.0]])
    decision = decide_block(raw, torch.tensor([-1]), policy["runtime"])
    assert int(decision.state) == NONIDLE
    assert "force_first_nonidle" in decision.overrides[0]
    # Not the first block: rule must not fire.
    decision = decide_block(raw, torch.tensor([IDLE]), policy["runtime"])
    assert int(decision.state) == IDLE


def test_cancel_while_voiced_at_candidate():
    policy = make_policy(
        ("runtime", "events", "cancel"), {"while_voiced": True}
    )
    policy["runtime"]["events"]["hold_ms"] = 400
    trace = []
    decoder = ScriptedDecoder([COMPLETE])
    stream = EventStream(
        400, decoder=decoder, policy=policy, on_transition=trace.append
    )
    stream.start_segment()
    stream.voiced = True
    _, _, reported, _ = stream.push(torch.zeros(1, 2, dtype=torch.long), 200)
    assert reported == INCOMPLETE
    assert trace and trace[-1]["kind"] == "cancel"
    assert trace[-1]["reason"] == "voiced"


def test_upstream_preset_loads():
    policy = load_policy(preset="upstream_261201")
    assert policy["runtime"]["block"]["force_first_nonidle"]["enabled"]
    assert policy["runtime"]["events"]["cancel"]["while_voiced"]
    assert policy["runtime"]["events"]["hold_scope"] == "posthoc"
    assert policy["runtime"]["segment"]["round_end"] == "explicit"


def test_event_switches_change_output_when_trigger_condition_is_met():
    """同一输入分别关闭/开启规则，检查 notice 真正变化，而不是只验证配置能载入。"""
    cases = (
        ("incomplete_wait", [INCOMPLETE, IDLE, IDLE], {"mode": "speak", "max_idle_blocks": 2}, "speak", None),
        ("force_idle_reset", [IDLE, IDLE], {"max_idle_blocks": 2}, "reset", "force_idle"),
        ("history_reset", [IDLE, IDLE], {"max_blocks": 2}, "reset", "history"),
        ("backchannel", [BACKCHANNEL], {}, "reset", "backchannel"),
        ("far_field_reset", [NONIDLE], {"require_no_speech": False, "rms_threshold": 0.02}, "reset", "far_field"),
    )
    for name, states, settings, kind, reason in cases:
        base = load_policy()
        base["runtime"]["events"][name].update(settings)
        base["runtime"]["events"][name]["enabled"] = False
        _, off, _ = run_blocks(base, states, rms=0.001)
        base["runtime"]["events"][name]["enabled"] = True
        _, on, _ = run_blocks(base, states, rms=0.001)
        predicate = lambda item: item["kind"] == kind and (reason is None or item.get("reason") == reason)
        assert not any(map(predicate, off)), name
        assert any(map(predicate, on)), name


def test_score_and_verdict_switches_change_selected_state():
    from soulx_swift.policy.config import FSM_5CLASS

    # Complete bias 改变 argmax；原始 logits 保持原样。
    policy = load_policy()
    raw = torch.tensor([[0.0, 4.0, 3.5, 0.0, 0.0]])
    policy["runtime"]["score"]["complete_bias"]["value"] = 1.0
    policy["runtime"]["score"]["complete_bias"]["enabled"] = False
    off = decide_block(raw, torch.tensor([NONIDLE]), policy["runtime"])
    policy["runtime"]["score"]["complete_bias"]["enabled"] = True
    on = decide_block(raw, torch.tensor([NONIDLE]), policy["runtime"])
    assert (int(off.state), int(on.state)) == (NONIDLE, COMPLETE)
    assert torch.equal(off.raw, on.raw)

    # 表格 FSM 阻止 idle 直接进入 complete。
    policy = load_policy()
    policy["runtime"]["score"]["fsm"]["table"]["allowed"] = FSM_5CLASS
    raw = torch.tensor([[0.0, 2.0, 8.0, 0.0, 0.0]])
    policy["runtime"]["score"]["fsm"]["table"]["enabled"] = False
    off = decide_block(raw, torch.tensor([IDLE]), policy["runtime"])
    policy["runtime"]["score"]["fsm"]["table"]["enabled"] = True
    on = decide_block(raw, torch.tensor([IDLE]), policy["runtime"])
    assert (int(off.state), int(on.state)) == (COMPLETE, NONIDLE)

    # Nonidle→Idle 裁决只在该转移上生效。
    policy = load_policy()
    raw = torch.tensor([[8.0, 0.0, 2.0, 3.0, 0.0]])
    policy["runtime"]["block"]["nonidle_to_idle_verdict"]["enabled"] = False
    off = decide_block(raw, torch.tensor([NONIDLE]), policy["runtime"])
    policy["runtime"]["block"]["nonidle_to_idle_verdict"]["enabled"] = True
    on = decide_block(raw, torch.tensor([NONIDLE]), policy["runtime"])
    assert (int(off.state), int(on.state)) == (IDLE, INCOMPLETE)
