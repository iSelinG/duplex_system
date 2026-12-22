import json
from types import SimpleNamespace

import pytest
import torch
from test_swift_woasr import tiny_config

from soulx_swift.eval_easyturn import native_decoder, run
from soulx_swift.model import NativeBlockDecoder, SoulXQwen3ForStatePrediction
from soulx_swift.turns import (
    BACKCHANNEL,
    COMPLETE,
    IDLE,
    INCOMPLETE,
    NONIDLE,
    StateStream,
)


@torch.no_grad()
def test_argmax_hold_only_changes_confirmed_events(tmp_path, monkeypatch):
    from soulx_swift.eval_easyturn import main

    model_dir = tmp_path / "model"
    SoulXQwen3ForStatePrediction(tiny_config()).save_pretrained(model_dir)
    # Include both C/I directly followed by speech, plus a nonidle -> idle.
    expected = [
        NONIDLE,
        IDLE,
        COMPLETE,
        NONIDLE,
        INCOMPLETE,
        NONIDLE,
        COMPLETE,
        BACKCHANNEL,
        IDLE,
    ]
    original_forward = SoulXQwen3ForStatePrediction.forward
    inputs = []

    def scripted_forward(self, input_ids, **kwargs):
        inputs.append(input_ids.tolist()[0])
        result = original_forward(self, input_ids=input_ids, **kwargs)
        state = expected[(len(inputs) - 1) % len(expected)]
        result.logits[:, -1] = 0
        result.logits[:, -1, state] = 1
        return result

    monkeypatch.setattr(SoulXQwen3ForStatePrediction, "forward", scripted_forward)
    data = tmp_path / "in.jsonl"
    row = {
        "audio_codes": [[1, 2]] * len(expected),
        "observed_until_ms": 1440,
        "speech_resumed_ms": [550],
        "speech_end_ms": 480,
    }
    data.write_text(
        "\n".join(
            json.dumps(dict(row, id=s, label=s)) for s in ("complete", "incomplete")
        )
    )
    out = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "eval_easyturn",
            "--model",
            str(model_dir),
            "--data",
            str(data),
            "--output",
            str(out),
            "--device",
            "cpu",
            "--finalize-mode",
            "argmax",
            "--hold-ms",
            "0",
            "240",
            "--trace-blocks",
            "--draws",
            "8",
        ],
    )
    main()
    summary = json.loads((out / "summary.json").read_text())
    assert (
        summary["finalize_mode"],
        summary["hold_scope"],
        summary["cancel_feedback"],
    ) == ("argmax", "posthoc", "none")
    traces = [
        json.loads((out / f"pred_b0_h{h}/turn_trace.jsonl").read_text().splitlines()[0])
        for h in (0, 240)
    ]
    assert traces[0]["blocks"] == traces[1]["blocks"]
    assert [b["final_state_id"] for b in traces[1]["blocks"]] == expected
    assert [b["previous_state_id"] for b in traces[1]["blocks"]] == [-1] + expected[:-1]
    assert len(inputs) == 2 * 2 * len(expected)
    n = len(expected)
    assert inputs[:n] == inputs[n : 2 * n]
    state_ids = tiny_config().soulx_layout["state_token_ids"]
    assert [block[0] for block in inputs[1:n]] == [state_ids[i] for i in expected[:-1]]
    assert [t["kind"] for t in traces[1]["transitions"]] == [
        "candidate",
        "cancel",
        "candidate",
        "confirm",
    ]
    assert "feedback_state_id" not in traces[1]["transitions"][1]
    assert [t["kind"] for t in traces[0]["transitions"]].count("confirm") == 2
    # The first onset cancelled the first C. BC alone does not cancel the second C.
    assert traces[1]["transitions"][-1]["at_ms"] == 1400
    assert summary["diagnostics"]["b0_h240"]["neg_by_label"]["incomplete"]["count"] == 1


def test_argmax_stream_exposes_pending_complete_and_keeps_history():
    decoder = NativeBlockDecoder(
        SoulXQwen3ForStatePrediction(tiny_config()).eval(), finalize_mode="argmax"
    )
    stream = StateStream(160, decoder=decoder)
    stream.start_segment()
    pair = torch.tensor([decoder.model.config.soulx_layout["audio_token_ids"][:2]])
    with torch.no_grad():
        hidden = decoder.model.model(
            torch.cat((decoder.header, pair), 1)
        ).last_hidden_state[0, -1]
        decoder.model.state_head.weight.zero_()
        decoder.model.state_head.weight[COMPLETE].copy_(hidden)
    state, _, reported, events = stream.push(pair, 200)
    assert (state.item(), reported, events) == (COMPLETE, COMPLETE, [])
    assert stream.advance(360, speech_resumed=True) == []
    assert decoder.previous.item() == COMPLETE and decoder.cache.get_seq_length() == 4
    for conflict in (
        {"cancel_feedback": "incomplete"},
        {"hold_scope": "round"},
        {"reset_on_candidate": True},
    ):
        with pytest.raises(ValueError, match="argmax"):
            StateStream(160, decoder=decoder, **conflict)


@pytest.mark.parametrize(
    "feedback,state_id", [("incomplete", INCOMPLETE), ("nonidle", NONIDLE)]
)
@pytest.mark.parametrize("sliding", [False, True])
@torch.no_grad()
def test_rewind_matches_corrected_prefix_after_two_speculative_blocks(
    feedback, state_id, sliding
):
    torch.manual_seed(32)
    cfg = tiny_config()
    cfg._attn_implementation = "eager"
    if sliding:
        cfg.sliding_window = 5
        cfg.layer_types = ["sliding_attention"]
    model = SoulXQwen3ForStatePrediction(cfg).eval()
    decoder = NativeBlockDecoder(model, 100.0)
    trace = []
    stream = StateStream(
        400, decoder=decoder, cancel_feedback=feedback, on_transition=trace.append
    )
    stream.start_segment()
    pairs = torch.tensor(cfg.soulx_layout["audio_token_ids"]).reshape(4, 2)
    stream.push(pairs[0:1], 200, warmup=True)
    stream.push(pairs[1:2], 360)  # pending candidate at block 1
    stream.push(pairs[2:3], 520)
    stream.push(pairs[3:4], 680)
    assert stream.advance(760, speech_resumed=True) == []  # onset wins at deadline
    cancel = trace[-1]
    assert (cancel["kind"], cancel["block_index"], cancel["feedback_state_id"]) == (
        "cancel",
        1,
        state_id,
    )
    assert cancel["kv_prefix_tokens"] == 7 and cancel["replayed_state_ids"] == [
        COMPLETE,
        COMPLETE,
    ]
    assert decoder.cache.get_seq_length() == 13 and stream.deadline_ms is None
    # Rebuild with native token IDs, using only ordinary forwards and an empty cache.
    corrected = [COMPLETE, state_id, COMPLETE, COMPLETE]
    prefix = list(cfg.soulx_layout["header_token_ids"])
    reference_cache = None
    for i, pair in enumerate(pairs):
        lead = (
            prefix[:]
            if i == 0
            else [cfg.soulx_layout["state_token_ids"][corrected[i - 1]]]
        )
        ref = model(
            input_ids=torch.tensor([lead + pair.tolist()]),
            past_key_values=reference_cache,
            use_cache=True,
        )
        reference_cache = ref.past_key_values
        prefix.extend(
            pair.tolist() + [cfg.soulx_layout["state_token_ids"][corrected[i]]]
        )
    for actual, expected in zip(
        decoder.cache.layers, reference_cache.layers, strict=True
    ):
        torch.testing.assert_close(actual.keys, expected.keys)
        torch.testing.assert_close(actual.values, expected.values)
    state, logits, reported, events = stream.push(pairs[0:1], 840)
    baseline = model(
        input_ids=torch.tensor([prefix + pairs[0].tolist()]), use_cache=False
    ).logits[:, -1]
    torch.testing.assert_close(logits, baseline, atol=1e-6, rtol=1e-4)
    assert state.item() == COMPLETE and reported == NONIDLE and events == []
    assert [(t["kind"], t["block_index"]) for t in trace] == [
        ("candidate", 1),
        ("cancel", 1),
        ("candidate", 4),
    ]
    assert stream.advance(1240)[0]["block_index"] == 4


def test_immediate_cancellation_forces_next_native_input_and_reset_drops_pending():
    cfg = tiny_config()
    model = SoulXQwen3ForStatePrediction(cfg).eval()
    dec = NativeBlockDecoder(model, 100.0)
    trace = []
    stream = StateStream(240, decoder=dec, on_transition=trace.append)
    stream.start_segment()
    pair = torch.tensor([cfg.soulx_layout["audio_token_ids"][:2]])
    stream.advance(200, speech_resumed=True)
    state, _, reported, events = stream.push(pair, 200)
    assert (state.item(), reported, events) == (COMPLETE, INCOMPLETE, [])
    assert dec.previous.item() == INCOMPLETE
    assert dec.history.item() == cfg.soulx_layout["state_token_ids"][INCOMPLETE]
    assert trace[-1]["replayed_blocks"] == 0
    stream.push(pair, 360)
    stream.start_segment(900)
    assert (trace[-1]["kind"], trace[-1]["reason"]) == ("drop", "segment_reset")
    assert dec.cache is None and stream.deadline_ms is None
    stream.push(pair, 1100)
    stream.end_segment(reason="eof")
    assert (trace[-1]["kind"], trace[-1]["reason"]) == ("drop", "eof")
    assert len([t for t in trace if t["kind"] == "cancel"]) == 1


def test_native_sweep_uses_each_holds_history_and_scores_confirmation_by_default(
    tmp_path,
):
    model_dir = tmp_path / "model"
    SoulXQwen3ForStatePrediction(tiny_config()).save_pretrained(model_dir)
    data = tmp_path / "in.jsonl"
    rows = [
        {
            "id": sid,
            "label": label,
            "audio_codes": [[1, 2]] * 6,
            "observed_until_ms": 960,
            "speech_resumed_ms": [380],
            "speech_end_ms": 200,
        }
        for sid, label in (("p", "complete"), ("n", "incomplete"))
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = SimpleNamespace(
        model=model_dir,
        data=data,
        dtype="float32",
        device="cpu",
        output=tmp_path / "out",
        bias=[100],
        hold_ms=[0, 400, 160],
        scorer=None,
        silero_jit=None,
        window_ms=None,
        baseline_outcomes=None,
        seed=5,
        draws=20,
    )
    run(args, native_decoder(args))

    def read(name):
        return json.loads((args.output / name).read_text().splitlines()[0])

    pred = read("pred_b100_h400/zh.jsonl")
    assert pred["event_time"] == "confirmed" and pred["miss_reason"] == "late"
    assert (
        pred["first_complete_ms"] == 920
        and pred["clock_scores"]["event"]["outcome"] == "on_time"
    )
    assert read("pred_b100_h160/zh.jsonl")["first_complete_ms"] == 360
    assert read("pred_b100_h0/zh.jsonl")["first_complete_ms"] == 200
    transitions = read("pred_b100_h400/turn_trace.jsonl")["transitions"]
    assert [(t["kind"], t["block_index"]) for t in transitions] == [
        ("candidate", 0),
        ("cancel", 0),
        ("candidate", 2),
        ("confirm", 2),
    ]
    assert (
        transitions[1]["feedback_state_id"] == INCOMPLETE
        and transitions[1]["replayed_blocks"] == 1
    )
    assert transitions[2]["decision"]["previous_state_id"] == COMPLETE
    summary = json.loads((args.output / "summary.json").read_text())
    assert summary["metrics"]["b100_h400"]["on_time"]["delta_pp"] == -100
    # Legacy product-only mode keeps the cancelled complete run latched.
    args.cancel_feedback = "none"
    args.output = tmp_path / "legacy"
    run(args, native_decoder(args))
    assert read("pred_b100_h400/zh.jsonl")["miss_reason"] == "no_event"
