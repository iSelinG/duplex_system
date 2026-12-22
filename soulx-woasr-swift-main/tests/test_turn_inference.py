import json
from types import SimpleNamespace

import numpy as np
import torch

from soulx_swift.eval_easyturn import first_event, paired_summary, run
from soulx_swift.turns import StateStream, next_states, replay
from soulx_swift.vad_start import SileroStartGate


def test_bias_moves_argmax_and_verdict_without_changing_backchannel_or_raw():
    raw = torch.tensor(
        [
            [0.0, 2.0, 1.0, 0.0, 0.0],
            [4.0, 0.0, 1.0, 1.5, 0.0],
            [0.0, 0.0, 0.0, 0.0, 9.0],
        ]
    )
    original = raw.clone()
    prev = torch.tensor([0, 1, 1])
    assert next_states(raw, prev).tolist() == [1, 3, 4]
    assert next_states(raw, prev, 1.25).tolist() == [2, 2, 4]
    assert torch.equal(original, raw)


def test_three_clocks_cancellation_merging_and_eof():
    assert replay([2, 2, 4, 2], [200, 360, 520, 680], [], 680, 0) == [
        {
            "block_index": i,
            "event_ms": t,
            "available_ms": a,
            "deadline_ms": a,
            "confirmed_ms": a,
        }
        for i, t, a in [(0, 40, 200), (3, 520, 680)]
    ]
    # A resumption exactly on the deadline cancels. A later resumption is too late.
    for onset, expected in [(239, []), (440, []), (441, [440])]:
        events = replay([2, 2], [200, 360], [onset], 500, 240)
        assert [e["confirmed_ms"] for e in events] == expected
    assert replay([2], [200], [], 359, 160) == []
    assert replay([2], [200], [200], 500, 160) == []
    assert replay([2], [200], [], 440, 240)[0]["event_ms"] == 40


def test_segment_reset_raw_feedback_and_public_hold():
    resets = []
    p = StateStream(240, reset_decoder=lambda: resets.append(1))
    p.start_segment(500)
    assert p.observe(2, 700) == (1, [])
    assert p.observe(4, 860) == (4, [])
    p.start_segment(900)
    assert len(resets) == 2 and p.advance(950) == []
    assert p.observe(2, 1100) == (1, [])
    assert p.advance(1344)[0] == {
        "block_index": 0,
        "event_ms": 940,
        "available_ms": 1100,
        "deadline_ms": 1340,
        "confirmed_ms": 1344,
    }


def test_silero_preroll_and_short_pause_resumption():
    g = SileroStartGate()
    frames = [np.full(512, i, dtype=np.float32) for i in range(45)]
    out = [
        g.push(frame, 0.8 if i in (18, 21, 40) else 0.1)
        for i, frame in enumerate(frames)
    ]
    assert out[18]["start_ms"] == 18 * 32 - 500
    assert len(out[18]["pcm"]) == 8512
    np.testing.assert_array_equal(out[18]["pcm"], np.concatenate(frames[:19])[-8512:])
    assert out[21]["speech_resumed"] and out[21]["start_ms"] is None
    assert out[40]["start_ms"] == 40 * 32 - 500


def test_sweep_reruns_each_bias_once_per_recording_and_pairs_by_id(tmp_path):
    data = tmp_path / "clips.jsonl"
    data.write_text(
        '{"id":"p","label":"complete","speech_end_ms":40,"speech_resumed_ms":[]}\n'
        '{"id":"n","label":"backchannel","speech_resumed_ms":[320]}\n'
    )
    calls = []

    def decode(row, bias):
        calls.append((row["id"], bias))
        return [2 if bias else 1, 4, 1], [200, 360, 520], 520

    args = SimpleNamespace(
        data=data,
        model="fixture",
        bias=[0, 1.25],
        hold_ms=[0, 240],
        silero_jit=None,
        scorer=None,
        window_ms=[0, 0],
        event_time="event",
        baseline_outcomes=None,
        seed=42,
        draws=100,
        output=tmp_path / "out",
    )
    run(args, decode)
    assert sorted(calls) == [("n", 0), ("n", 1.25), ("p", 0), ("p", 1.25)]
    report = json.loads((args.output / "summary.json").read_text())["metrics"]
    prediction = json.loads(
        (args.output / "pred_b1.25_h240/zh.jsonl").read_text().splitlines()[0]
    )
    assert prediction["schema"] == "easyturn_first_event_v1"
    assert (
        prediction["first_complete_ms"] == 40
        and prediction["outcome_plus_160ms"] == "miss"
    )
    assert prediction["complete_events"][0]["confirmed_ms"] == 440
    sensitivity = json.loads((args.output / "summary.json").read_text())[
        "clock_sensitivity_plus_160ms"
    ]
    assert sensitivity["b1.25_h240"] == {
        "changed_recordings": 1,
        "changes": {"on_time_to_miss": 1},
    }
    assert report["b1.25_h240"]["on_time"]["paired_ci95_pp"] == [100, 100]
    assert report["b1.25_h0"]["false_interrupt"]["count"] == 1
    assert report["b1.25_h240"]["false_interrupt"]["count"] == 0
    group = {"n": "correct_hold", "p": "on_time", "p2": "miss"}
    assert paired_summary({"x": dict(reversed(list(group.items())))}, group, 100, 7)[
        "x"
    ]["on_time"]["paired_ci95_pp"] == [0, 0]
    assert (
        first_event(
            {"label": "wait", "speech_end_ms": 200},
            [{"event_ms": 49}, {"event_ms": 200}],
            [-150, 600],
        )
        == "early"
    )


def test_real_native_sweep_entry_and_legacy_scorer_passthrough(tmp_path):
    from test_swift_woasr import tiny_config

    from soulx_swift.eval_easyturn import native_decoder
    from soulx_swift.model import SoulXQwen3ForStatePrediction

    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    model.save_pretrained(tmp_path / "model")
    data = tmp_path / "clips.jsonl"
    rows = [
        {
            "id": name,
            "label": label,
            "audio_codes": [[1, 2], [3, 4], [5, 6]],
            "state_label_ids": [2, 3, -100],
            "observed_until_ms": 480,
            "speech_resumed_ms": [],
        }
        for name, label in [("pos", "complete"), ("neg", "backchannel")]
    ]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    scorer = tmp_path / "scorer.py"
    scorer.write_text(
        "def score(row, events):\n"
        '    return {"key": row["id"], "times": [e["event_ms"] for e in events]}, '
        '"on_time" if row["id"] == "pos" else "false_interrupt"\n'
    )
    args = SimpleNamespace(
        data=data,
        model=tmp_path / "model",
        dtype="float32",
        device="cpu",
        bias=[100.0],
        hold_ms=[0, 160],
        scorer=scorer,
        window_ms=None,
        baseline_outcomes=None,
        silero_jit=None,
        seed=9,
        draws=20,
        output=tmp_path / "out",
    )
    run(args, native_decoder(args))
    pred = (args.output / "pred_b100_h160/zh.jsonl").read_text().splitlines()
    assert [json.loads(s) for s in pred] == [
        {"key": "pos", "times": [40]},
        {"key": "neg", "times": [40]},
    ]
    trace = json.loads(
        (args.output / "pred_b100_h160/turn_trace.jsonl").read_text().splitlines()[0]
    )
    candidate, confirm = trace["transitions"]
    assert candidate["kind"] == "candidate" and confirm["kind"] == "confirm"
    assert candidate["decision"]["feedback_state_id"] == 2
    assert len(candidate["decision"]["raw_logits"]) == 5
    assert abs(sum(candidate["decision"]["raw_probabilities"]) - 1) < 1e-5
    buckets = json.loads((args.output / "summary.json").read_text())[
        "block_metrics_by_bias"
    ]["b100"]
    assert buckets["recall"]["complete"] == 1 and buckets["incomplete_as_complete"] == 2


def test_archive_window_inclusive_and_miss_reasons():
    from soulx_swift.eval_easyturn import ARCHIVE_WINDOW_MS, first_event_detail

    row = {"label": "wait", "speech_end_ms": 600}
    for first, outcome, reason in [
        (449, "early", None),
        (450, "on_time", None),
        (1200, "on_time", None),
        (1201, "miss", "late"),
        (None, "miss", "no_event"),
    ]:
        events = (
            [{"event_ms": first, "confirmed_ms": 1800}] if first is not None else []
        )
        detail = first_event_detail(row, events, ARCHIVE_WINDOW_MS, clock="event")
        assert (detail["outcome"], detail["miss_reason"]) == (outcome, reason)
    assert (
        first_event(row, [{"event_ms": 449}, {"event_ms": 600}], ARCHIVE_WINDOW_MS)
        == "early"
    )
    assert (
        first_event(
            {"label": "backchannel"},
            [{"event_ms": 40}],
            ARCHIVE_WINDOW_MS,
            offset_ms=160,
        )
        == "false_interrupt"
    )


def test_baseline_keeps_manifest_strata():
    import pytest

    from soulx_swift.eval_easyturn import check_outcome

    with pytest.raises(ValueError, match="incompatible"):
        check_outcome({"id": "x", "label": "wait"}, "correct_hold")


def test_hold_lifecycle_speech_eof_overlap_and_reset():
    trace = []
    assert replay([2, 2], [200, 360], [360], 500, 160, on_transition=trace.append) == []
    assert [(e["kind"], e["at_ms"], e["block_index"]) for e in trace] == [
        ("candidate", 200, 0),
        ("cancel", 360, 0),
    ]
    trace.clear()
    assert not replay([2], [200], [200], 300, 160, on_transition=trace.append)
    assert [e["kind"] for e in trace] == ["candidate", "cancel"]
    trace.clear()
    events = replay(
        [2, 1, 2], [200, 360, 520], [], 650, 400, on_transition=trace.append
    )
    assert [e["kind"] for e in trace] == [
        "candidate",
        "candidate",
        "suppress",
        "confirm",
    ]
    assert events[0]["block_index"] == 0 and events[0]["confirmed_ms"] == 600
    trace.clear()
    assert not replay([2], [200], [], 310, 160, on_transition=trace.append)
    assert trace[-1]["reason"] == "eof" and trace[-1]["at_ms"] == 310
    trace.clear()
    stream = StateStream(160, on_transition=trace.append)
    stream.start_segment()
    stream.observe(2, 200)
    stream.start_segment(1000)
    assert trace[-1]["kind"] == "drop" and trace[-1]["reason"] == "segment_reset"
    assert stream.advance(1160) == []


def test_raw_and_verdict_trigger_diagnostics_preserve_logits():
    from soulx_swift.turn_diagnostics import candidate_decisions

    raw = torch.tensor(
        [
            [0.0, 4.0, 0.0, 0.0, 0.0],
            [4.0, 0.0, 1.0, 1.5, 0.0],
            [0.0, 0.0, 0.0, 0.0, 8.0],
            [0.0, 2.0, 1.0, 0.0, 0.0],
        ]
    )
    states = torch.tensor([1, 2, 4, 2])
    original = raw.clone()
    trace = candidate_decisions(states, raw, 1.25)
    assert list(trace) == [1, 3]
    assert trace[1]["raw_argmax"] == trace[1]["biased_argmax"] == 0
    assert trace[1]["used_verdict"] and trace[1]["zero_bias_state_same_history"] == 3
    assert trace[3]["raw_argmax"] == 1 and trace[3]["biased_argmax"] == 2
    assert trace[3]["bias_changed_decision"] and not trace[3]["used_verdict"]
    assert np.allclose(trace[1]["raw_probabilities"], original[1].softmax(-1))
    assert trace[1]["raw_logits"] == original[1].tolist()
    assert torch.equal(original, raw)


def test_clock_scores_neg_buckets_tail_and_baseline(tmp_path):
    import pytest

    from soulx_swift.eval_easyturn import keyed_outcomes

    rows = [
        {
            "id": "p",
            "label": "complete",
            "speech_end_ms": 40,
            "source_audio_end_ms": 300,
            "source_subgroup": "real",
        },
        {"id": "miss", "label": "wait", "speech_end_ms": 40},
        {
            "id": "bc",
            "label": "backchannel",
            "speech_resumed_ms": [320],
            "last_voiced_ms": 35,
            "source_subgroup": "synthetic",
        },
        {"id": "inc", "label": "incomplete", "source_audio_end_ms": 100},
    ]
    data = tmp_path / "in.jsonl"
    data.write_text(
        "".join(json.dumps({"speech_resumed_ms": [], **r}) + "\n" for r in rows)
    )

    def decode(row, bias):
        if row["id"] == "miss":
            return [2], [200], 230
        return [2, 0, 0], [200, 360, 520], 520

    args = SimpleNamespace(
        data=data,
        model="fixture",
        dtype="float32",
        device="cpu",
        bias=[0],
        hold_ms=[160, 0],
        scorer=None,
        window_ms=[-150, 200],
        baseline_outcomes=None,
        silero_jit=None,
        seed=5,
        draws=10,
        output=tmp_path / "out",
        # No clock flag: real confirmation must drive the main table and paired baseline.
    )
    run(args, decode)
    result = json.loads((args.output / "summary.json").read_text())
    assert result["event_time"] == "confirmed"
    diag = result["diagnostics"]["b0_h160"]
    assert diag["by_clock"]["event"]["metrics"]["on_time"]["count"] == 1
    assert diag["by_clock"]["confirmed"]["miss_breakdown"] == {"late": 1, "no_event": 1}
    assert result["metrics"]["b0_h160"]["on_time"]["count"] == 0
    assert diag["confirmation_latency"]["all_triggered_pos"] == {
        "n": 1,
        "p50_ms": 320,
        "p90_ms": 320,
    }
    assert diag["eof_pending_without_confirmation_pos"] == 1
    assert diag["neg_by_label"]["backchannel"]["rate_percent"] == 0
    assert diag["neg_by_label"]["incomplete"]["rate_percent"] == 100
    assert diag["neg_first_confirm_timing"]["incomplete"][
        "observed_after_source_end"
    ] == {"count": 1, "known": 1, "unknown": 0}
    assert (
        diag["neg_first_confirm_timing"]["incomplete"]["event_after_last_voiced"][
            "unknown"
        ]
        == 1
    )
    assert diag["neg_vs_same_bias_h0"]["backchannel"]["rescued_ids"] == ["bc"]
    assert diag["by_source_subgroup"]["real"]["miss"]["n"] == 1
    assert diag["by_source_subgroup"]["unknown"]["false_interrupt"]["n"] == 1
    trace = {
        r["id"]: r
        for r in map(
            json.loads,
            (args.output / "pred_b0_h160/turn_trace.jsonl").read_text().splitlines(),
        )
    }
    assert trace["p"]["transitions"][-1]["observed_after_source_end"]
    assert trace["inc"]["transitions"][0]["event_after_source_end"] is False
    assert trace["bc"]["transitions"][0]["event_after_last_voiced"] is True
    assert trace["bc"]["transitions"][0]["event_after_source_end"] is None
    baseline = args.output / "pred_b0_h160/outcomes.jsonl"
    assert keyed_outcomes(baseline, "event", args.window_ms)["p"] == "on_time"
    assert keyed_outcomes(baseline, "confirmed", args.window_ms)["p"] == "miss"
    with pytest.raises(ValueError, match="window differs"):
        keyed_outcomes(baseline, "confirmed", [-150, 800])
    old = tmp_path / "old.jsonl"
    old.write_text('{"id":"p","outcome":"miss"}\n')
    with pytest.raises(ValueError, match="no outcomes for the confirmed clock"):
        keyed_outcomes(old, "confirmed", args.window_ms)

    with pytest.raises(ValueError, match="explicit window_ms"):
        keyed_outcomes(old, "event", [-150, 800])
    assert keyed_outcomes(old, "event", [-150, 600]) == {"p": "miss"}


def test_silero_marks_distinguishes_strict_endpoint_and_observed_onsets():
    from soulx_swift.vad_start import silero_marks

    class VAD:
        def reset_states(self):
            self.probabilities = iter([0.5, 0.0, 0.75])

        def __call__(self, frame, rate):
            assert frame.shape == (512,) and rate == 16000
            return next(self.probabilities)

    frames = [np.zeros(n, dtype=np.float32) for n in (512, 512, 16)]
    assert silero_marks(frames, VAD()) == (96, [32])
    assert silero_marks(frames[:1], VAD()) == (None, [32])


def test_conditional_bias_changes_only_weak_raw_nonidle_promotions():
    import pytest

    from soulx_swift.turns import biased_logits

    raw = torch.tensor(
        [
            [0, 1, 0, 0, 0],  # weak complete
            [-4, 2, 1.9, -4, -4],  # competitive complete
            [0, 0, 2, 0, 0],  # raw complete
            [4, 0, 1, 1.5, 0],  # nonidle->idle verdict
            [0, 0, 0, 0, 4],  # raw backchannel
        ],
        dtype=torch.float32,
    )
    original = raw.clone()
    previous = torch.ones(5, dtype=torch.long)
    assert next_states(raw, previous, 1.5).tolist() == [2, 2, 2, 2, 4]
    assert next_states(raw, previous, 1.5, 0.30).tolist() == [1, 2, 2, 2, 4]
    boundary = raw[0].softmax(-1)[2].item()
    assert next_states(raw[:1], previous[:1], 1.5, boundary).item() == 2
    for bias in (0, -1.5):
        assert torch.equal(biased_logits(raw, bias, 0.30), biased_logits(raw, bias))
    assert torch.equal(raw, original)
    with pytest.raises(ValueError, match="nonidle_min_complete_prob"):
        biased_logits(raw, 0, float("nan"))


@torch.no_grad()
def test_native_ablation_feedback_and_external_paired_ids(tmp_path):
    from test_swift_woasr import tiny_config

    from soulx_swift.eval_easyturn import native_decoder
    from soulx_swift.model import NativeBlockDecoder, SoulXQwen3ForStatePrediction

    torch.manual_seed(71)
    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    layout = model.config.soulx_layout
    pair = layout["audio_token_ids"][:2]
    ids = torch.tensor([layout["header_token_ids"] + pair])
    h = model.model(ids).last_hidden_state[0, -1]
    model.state_head.weight.zero_()
    model.state_head.weight[1].copy_(h / h.square().sum())
    decoder = NativeBlockDecoder(model, 1.5, nonidle_min_complete_prob=0.30)
    assert decoder.push(torch.tensor([pair]))[0].item() == 1
    assert decoder.history.item() == layout["state_token_ids"][1]

    weights = tmp_path / "model"
    model.save_pretrained(weights)
    data = tmp_path / "clips.jsonl"
    rows = [
        {
            "id": label,
            "label": label,
            "audio_codes": [[0, 1]],
            "observed_until_ms": 160,
            "speech_end_ms": 100,
            "last_voiced_ms": 90,
            "source_audio_end_ms": 160,
        }
        for label in ("complete", "incomplete", "backchannel")
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = SimpleNamespace(
        model=weights,
        data=data,
        dtype="float32",
        device="cpu",
        bias=[1.5],
        hold_ms=[0],
        scorer=None,
        silero_jit=None,
        baseline_outcomes=None,
        seed=5,
        draws=20,
        window_ms=[-150, 800],
        output=tmp_path / "uniform",
    )
    run(args, native_decoder(args))
    base_report = json.loads((args.output / "summary.json").read_text())
    assert base_report["diagnostics"]["b1.5_h0"]["first_confirm_routes_by_label"][
        "incomplete"
    ] == {"bias_promoted_nonidle": 1}
    uniform = args.output / "pred_b1.5_h0"
    events = json.loads((uniform / "turn_trace.jsonl").read_text().splitlines()[0])[
        "transitions"
    ]
    assert (
        events[1]["observed_after_last_voiced"]
        and not events[1]["event_after_last_voiced"]
    )
    assert not events[1]["observed_after_source_end"]
    args.output = tmp_path / "gated"
    args.nonidle_min_complete_prob = 0.3
    args.baseline_outcomes = uniform / "outcomes.jsonl"
    run(args, native_decoder(args))
    summary = json.loads((args.output / "summary.json").read_text())
    assert summary["nonidle_min_complete_prob"] == 0.3
    detail = summary["diagnostics"]["b1.5_h0"]["neg_vs_baseline"]
    assert detail["incomplete"]["rescued_ids"] == ["incomplete"]
    assert detail["backchannel"]["rescued_ids"] == ["backchannel"]
    assert summary["metrics"]["b1.5_h0"]["on_time"]["delta_pp"] == -100
    trace = json.loads(
        (args.output / "pred_b1.5_h0/turn_trace.jsonl").read_text().splitlines()[0]
    )
    assert trace["blocked_nonidle_promotions"] == [0] and not trace["transitions"]
