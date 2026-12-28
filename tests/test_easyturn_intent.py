"""End-to-end threshold sweeps on one tiny shared four-state checkpoint."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from test_swift_woasr import tiny_config

from soulx_swift.data import STATES
from soulx_swift.eval_easyturn import TurnOptions, main, native_decoder
from soulx_swift.model import SoulXQwen3ForStatePrediction
from soulx_swift.turns import COMPLETE, IDLE, INCOMPLETE, NONIDLE


@pytest.fixture
def checkpoint(tmp_path):
    config = tiny_config()
    config.soulx_intent = {"version": 1, "loss_weight": 1.0}
    model = SoulXQwen3ForStatePrediction(config)
    with torch.no_grad():
        # Equal state logits and a known P(intent)=0.5 on every block.
        for parameter in model.parameters():
            parameter.zero_()
    model.save_pretrained(tmp_path / "model")
    return tmp_path / "model"


def test_easyturn_intent_suppresses_before_feedback_and_keeps_neg_labels(
    tmp_path, monkeypatch, checkpoint
):
    data = tmp_path / "tiny.jsonl"
    clip = {
        "observed_until_ms": 640,
        "audio_codes": [[0, 1]] * 4,
        "speech_resumed_ms": [],
    }
    rows = [
        dict(clip, id="pos", label="complete", speech_end_ms=320),
        dict(clip, id="neg", label="backchannel", state_label_ids=[4, 4, 0, 0]),
    ]
    data.write_text("\n".join(map(json.dumps, rows)))

    def evaluate(name, *flags):
        output = tmp_path / name
        argv = [
            "eval_easyturn",
            "--model",
            str(checkpoint),
            "--device",
            "cpu",
            "--data",
            str(data),
            "--output",
            str(output),
            "--bias",
            "1",
            "--hold-ms",
            "240",
            "--draws",
            "8",
            *flags,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        main()
        trace_path = output / "pred_b1_h240" / "turn_trace.jsonl"
        return (
            json.loads((output / "summary.json").read_text()),
            json.loads(trace_path.read_text().splitlines()[0]),
        )

    report, trace = evaluate("off")
    assert report["accept_intent_threshold"] is None
    assert report["metrics"]["b1_h240"]["on_time"]["count"] == 1
    assert report["diagnostics"]["b1_h240"]["neg_by_label"]["backchannel"]["count"] == 1
    assert trace["intent_prob"] == [0.5] * 4
    assert trace["intent_suppressed"] == [False] * 4
    candidate, confirmed = trace["transitions"]
    assert candidate["decision"]["intent_prob"] == 0.5
    assert confirmed["at_ms"] == 440
    report, trace = evaluate(
        "gate", "--accept-intent-threshold", "0.6", "--trace-blocks"
    )
    assert report["state_order"] == list(STATES[:4])
    assert report["accept_intent_threshold"] == trace["accept_intent_threshold"] == 0.6
    assert report["metrics"]["b1_h240"]["miss"]["count"] == 1
    assert report["metrics"]["b1_h240"]["false_interrupt"]["count"] == 0
    assert not trace["transitions"]
    assert [b["previous_state_id"] for b in trace["blocks"]] == [-1, 0, 0, 0]
    for b in trace["blocks"]:
        assert b["intent_suppressed"] and b["intent_prob"] == 0.5
        assert b["candidate_id"] == 2 and b["final_state_id"] == 0
    # Recording label remains BC for FI. Its voiced blocks score as nonidle.
    metrics = report["block_metrics_by_config"]["b1_h240"]
    assert metrics["order"] == list(STATES[:4])
    assert metrics["confusion_true_by_predicted"][1] == [2, 0, 0, 0]


def test_intent_traces_count_live_steps_only_and_survive_reset(checkpoint):
    args = SimpleNamespace(
        model=checkpoint, dtype="float32", device="cpu", accept_intent_threshold=0.5
    )
    row = {
        "id": "x",
        "observed_until_ms": 640,
        "audio_codes": [[0, 1]] * 4,
        "speech_resumed_ms": [380],
    }
    _, clip, _, transitions = next(
        native_decoder(args).trajectories(row, 1.0, [240], "incomplete")
    )
    assert clip.intent_prob == [0.5] * 4
    assert next(t for t in transitions if t["kind"] == "cancel")["replayed_blocks"] == 1

    args.segment_mode = "silero-rounds"
    row["silero_marks"] = [
        {"frame_end_ms": 32, "voiced": True, "start_ms": 0, "end": False}
    ]
    _, clip, events, _ = next(
        native_decoder(args).trajectories(row, 1.0, [0], "incomplete")
    )
    assert events[0]["confirmed_ms"] == 200
    assert clip.intent_prob == [0.5]
    assert clip.intent_suppressed == [False]


def test_intent_gate_requires_compatible_model_and_options(tmp_path, checkpoint):
    args = SimpleNamespace(
        model=checkpoint, dtype="float32", device="cpu", accept_intent_threshold=2.0
    )
    with pytest.raises(ValueError):
        TurnOptions.from_args(args)
    args.accept_intent_threshold = 0.5
    args.minimal_fsm = True
    row = {"id": "x", "observed_until_ms": 160, "audio_codes": [[0, 1]]}
    with pytest.raises(ValueError):
        next(native_decoder(args).trajectories(row, 0, [0], "none"))
    args.minimal_fsm = False
    args.model = tmp_path / "five"
    SoulXQwen3ForStatePrediction(tiny_config()).save_pretrained(args.model)
    with pytest.raises(ValueError, match="intent head"):
        native_decoder(args)


def test_barge_in_threshold_requires_v2(tmp_path, checkpoint):
    args = SimpleNamespace(
        model=checkpoint, dtype="float32", device="cpu", barge_in_threshold=float("nan")
    )
    with pytest.raises(ValueError):
        TurnOptions.from_args(args)
    args.barge_in_threshold = 0.0
    with pytest.raises(ValueError, match="v2"):
        native_decoder(args)
    args.model = tmp_path / "five"
    SoulXQwen3ForStatePrediction(tiny_config()).save_pretrained(args.model)
    with pytest.raises(ValueError, match="v2"):
        native_decoder(args)


@pytest.fixture
def v2_model(tmp_path, monkeypatch):
    config = tiny_config()
    config.soulx_intent = {"version": 2, "loss_weight": 1.0}
    model = tmp_path / "v2"
    SoulXQwen3ForStatePrediction(config).save_pretrained(model)
    original = SoulXQwen3ForStatePrediction.forward

    def scripted(self, input_ids, **kwargs):
        out = original(self, input_ids=input_ids, **kwargs)
        # Encode a scripted state and intent logit in the two GLM codes.
        table = config.soulx_layout["audio_token_ids"]
        state, score = map(table.index, input_ids[0, -2:].tolist())
        out.logits[:, -1] = 0
        out.logits[:, -1, state] = 1
        out.intent_logits[:, -1] = score - 4
        return out

    monkeypatch.setattr(SoulXQwen3ForStatePrediction, "forward", scripted)
    return model


def scripted_row(*steps):
    return {
        "id": "x",
        "observed_until_ms": 160 * len(steps),
        "audio_codes": [[state, score + 4] for state, score in steps],
    }


def test_v2_shared_threshold_changes_fi_and_traces_held_complete(
    tmp_path, monkeypatch, v2_model
):
    row = scripted_row(
        (NONIDLE, 0),
        (NONIDLE, -4),
        (COMPLETE, -4),
        (IDLE, 3),
        (NONIDLE, 3),
        (COMPLETE, -4),
    )
    data = tmp_path / "blocks.jsonl"
    data.write_text(
        "\n".join(
            json.dumps(dict(row, id=label, label=label, speech_end_ms=480))
            for label in ("complete", "backchannel")
        )
    )

    def evaluate(name, *flags):
        output = tmp_path / name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "eval_easyturn",
                "--model",
                str(v2_model),
                "--device",
                "cpu",
                "--data",
                str(data),
                "--output",
                str(output),
                "--finalize-mode",
                "argmax",
                "--draws",
                "8",
                *flags,
            ],
        )
        main()
        trace = output / "pred_b0_h0" / "turn_trace.jsonl"
        return (
            json.loads((output / "summary.json").read_text()),
            json.loads(trace.read_text().splitlines()[1]),
        )

    baseline, original_trace = evaluate("off")
    assert "barge_in_threshold" not in baseline
    assert "barge_in_active" not in original_trace
    assert baseline["metrics"]["b0_h0"]["false_interrupt"]["count"] == 1
    compact, trace = evaluate("compact", "--barge-in-threshold", "0.5")
    detailed, detail = evaluate(
        "detailed", "--accept-intent-threshold", "0.5", "--trace-blocks"
    )
    for config in (compact, detailed, trace, detail):
        assert config["barge_in_threshold"] == config["accept_intent_threshold"] == 0.5
    assert trace["first_barge_in_ms"] == detail["first_barge_in_ms"] == 200
    assert trace["first_barge_in_state"] == detail["first_barge_in_state"] == "nonidle"
    assert compact["diagnostics"]["b0_h0"]["first_barge_in_by_label"] == {
        "backchannel": {"nonidle": 1},
        "complete": {"nonidle": 1},
    }
    assert trace["barge_in_triggered"] == [True, False, False, False, True, False]
    assert trace["barge_in_active"] == [True, True, True, False, True, True]
    assert not any(trace["intent_suppressed"])
    assert detail["blocks"][3]["previous_state_id"] == COMPLETE
    for key in ("barge_in_triggered", "barge_in_active", "intent_suppressed"):
        assert [block[key] for block in detail["blocks"]] == trace[key]
    strict, no_hits = evaluate("strict", "--barge-in-threshold", "1")
    assert no_hits["first_barge_in_ms"] is None
    assert no_hits["first_barge_in_state"] is None
    assert not any(no_hits["barge_in_active"])
    assert no_hits["intent_suppressed"] == [False, False, True, False, False, True]
    assert strict["metrics"]["b0_h0"]["false_interrupt"]["count"] == 0
    assert strict["metrics"]["b0_h0"]["miss"]["count"] == 1
    for report in (compact, detailed):
        assert report["metrics"] == baseline["metrics"]


def test_v2_complete_can_claim_then_release_and_incomplete_can_reacquire(v2_model):
    args = SimpleNamespace(
        model=v2_model,
        dtype="float32",
        device="cpu",
        barge_in_threshold=0.8,
        accept_intent_threshold=0.5,
        trace_blocks=True,
    )
    row = scripted_row(
        (NONIDLE, 0),  # 0.5 doesn't meet the N/I threshold.
        (COMPLETE, 0),  # 0.5 meets the separate C threshold.
        (COMPLETE, 3),  # The same C run cannot issue a second stop.
        (IDLE, 3),
        (COMPLETE, -4),  # No floor left after confirmation.
        (INCOMPLETE, 3),
        (IDLE, -4),
        (COMPLETE, -4),
    )
    _, clip, events, _ = next(native_decoder(args).trajectories(row, 0, [0], "none"))
    assert [e["block_index"] for e in events] == [1, 7]
    assert [i for i, hit in enumerate(clip.barge_in_triggered) if hit] == [1, 5]
    assert clip.blocks[2]["previous_state_id"] == COMPLETE
    assert clip.intent_suppressed[4] and clip.blocks[5]["previous_state_id"] == IDLE
    assert all(clip.barge_in_active[5:]) and not clip.intent_suppressed[7]


def test_v2_cancel_restores_floor_acquired_on_complete_after_replay(v2_model):
    args = SimpleNamespace(
        model=v2_model, dtype="float32", device="cpu", barge_in_threshold=0.5
    )
    row = scripted_row(
        (NONIDLE, -4),
        (NONIDLE, -4),
        (COMPLETE, 3),
        (IDLE, -4),
        (NONIDLE, -4),
        (COMPLETE, -4),
        (IDLE, -4),
        (IDLE, -4),
    )
    row["speech_resumed_ms"] = [700]  # H240 on block 2, after block 3 entered KV
    sweep = native_decoder(args).trajectories(row, 0, [0, 240], "incomplete")
    (_, h0, immediate, _), (_, clip, events, transitions) = sweep
    assert [e["confirmed_ms"] for e in immediate] == [520]
    assert h0.intent_suppressed[5]
    assert next(t for t in transitions if t["kind"] == "cancel")["replayed_blocks"] == 1
    assert [i for i, hit in enumerate(clip.barge_in_triggered) if hit] == [2]
    assert all(clip.barge_in_active[4:6])
    assert not any(clip.intent_suppressed)
    assert [e["confirmed_ms"] for e in events] == [1240]


def test_v2_posthoc_cancel_can_accept_an_immediately_following_weak_c(v2_model):
    args = SimpleNamespace(
        model=v2_model,
        dtype="float32",
        device="cpu",
        barge_in_threshold=0.8,
        finalize_mode="argmax",
    )
    row = scripted_row((COMPLETE, 3), (COMPLETE, -4), (IDLE, -4), (IDLE, -4))
    row["speech_resumed_ms"] = [280]
    _, clip, events, trace = next(
        native_decoder(args).trajectories(row, 0, [240], "none")
    )
    assert [t["kind"] for t in trace] == ["candidate", "cancel", "candidate", "confirm"]
    assert [e["confirmed_ms"] for e in events] == [600]
    assert clip.barge_in_triggered == [True, False, False, False]
    assert clip.barge_in_active[:2] == [True, True]
