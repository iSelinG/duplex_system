import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_swift_woasr import tiny_config

from soulx_swift.encode_glm import BLOCK, HISTORY, convert
from soulx_swift.eval_easyturn import native_decoder, run
from soulx_swift.model import NativeBlockDecoder, SoulXQwen3ForStatePrediction
from soulx_swift.turns import COMPLETE, StateStream, next_states
from soulx_swift.vad_start import SileroStartGate


def test_raw_complete_threshold_and_minimal_mask():
    raw = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [4.0, 0.0, 1.0, 1.5, 0.0],
        ]
    )
    prev = torch.tensor([1, 1, 1])
    exact = raw[0].softmax(-1)[2].item()
    assert next_states(
        raw, prev, 1.5, speaking=True, raw_complete_threshold=exact
    ).tolist() == [1, 2, 2]
    assert next_states(
        raw, prev, 1.5, speaking=False, raw_complete_threshold=exact
    ).tolist() == [2, 2, 2]
    assert next_states(
        raw, prev, 1.5, speaking=True, raw_complete_threshold=exact - 1e-4
    ).tolist() == [2, 2, 2]
    scores = torch.tensor([[0.0, 0.0, 3.0, 1.0, 2.0]]).expand(5, -1)
    assert next_states(
        scores, torch.tensor([-1, 0, 1, 2, 3]), minimal_fsm=True
    ).tolist() == [4, 4, 2, 4, 2]


class TwoOnsets:
    def reset_states(self):
        self.i = 0

    def __call__(self, frame, rate):
        assert len(frame) == 512 and rate == 16000
        probability = 0.9 if self.i in (18, 45) else 0.0
        self.i += 1
        return probability


def prepared_row(tmp_path, round_end="silero"):
    source = tmp_path / "audio.wav"
    pcm = np.full(60 * 512, 200, dtype="<i2")
    with wave.open(str(source), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(pcm.tobytes())
    source_manifest = tmp_path / "raw.jsonl"
    source_manifest.write_text(
        json.dumps(
            {
                "id": "pos",
                "audio": source.name,
                "label": "complete",
                "speech_end_ms": 980,
            }
        )
    )

    def encode(windows):
        return [
            [int(np.any(w[:HISTORY])), int(np.any(w[HISTORY : HISTORY + BLOCK]))]
            for w in windows
        ]

    encode.codebook_sha256 = "tiny"
    dest = tmp_path / "codes.jsonl"
    convert(source_manifest, dest, encode, 4, vad=TwoOnsets(), round_end=round_end)
    return json.loads(dest.read_text())


def options(tmp_path, model):
    checkpoint = tmp_path / "weights"
    model.save_pretrained(checkpoint)
    return SimpleNamespace(
        model=checkpoint,
        dtype="float32",
        device="cpu",
        data=tmp_path / "in.jsonl",
        output=tmp_path / "out",
        segment_mode="silero-rounds",
        cancel_feedback="incomplete",
        bias=[100.0],
        hold_ms=[240],
        scorer=None,
        silero_jit=None,
        baseline_outcomes=None,
        event_time="event",
        event_offset_ms=160,
        window_ms=[-150, 800],
        seed=3,
        draws=8,
    )


def test_exact_preroll_round_resets_clocks_and_first_confirm(tmp_path):
    row = prepared_row(tmp_path)
    assert row["speech_resumed_ms"] == [608, 1472]
    assert set(row["round_audio_codes"]) == {str(76 * 16), str(940 * 16)}
    assert all(pairs[0] == [0, 1] for pairs in row["round_audio_codes"].values())
    assert (
        row["silero_marks"][2]["end"] and row["silero_marks"][2]["frame_end_ms"] == 1120
    )
    args = options(tmp_path, SoulXQwen3ForStatePrediction(tiny_config()).eval())
    args.data.write_text(
        "\n".join(json.dumps(r) for r in (row, dict(row, id="neg", label="incomplete")))
    )
    decoder = native_decoder(args)
    run(args, decoder)
    folder = args.output / "pred_b100_h240"

    def first(file):
        return json.loads((folder / file).read_text().splitlines()[0])

    trace = first("turn_trace.jsonl")
    assert [
        (r["start_ms"], r["warmup_blocks"], r["end_reason"]) for r in trace["rounds"]
    ] == [(76, 3, "confirmed"), (940, 3, "confirmed")]
    confirms = [t for t in trace["transitions"] if t["kind"] == "confirm"]
    assert [
        (t["round_index"], t["block_index"], t["event_ms"], t["at_ms"])
        for t in confirms
    ] == [(0, 3, 596, 996), (1, 3, 1460, 1860)]
    candidates = [t for t in trace["transitions"] if t["kind"] == "candidate"]
    assert candidates[0]["trajectory_index"] != candidates[1]["trajectory_index"]
    assert all(t["decision"]["biased_argmax"] == COMPLETE for t in candidates)
    pred = first("zh.jsonl")
    assert (
        pred["first_complete_ms"] == 756
        and pred["clock_scores"]["confirmed"]["first_complete_ms"] == 996
    )
    _, clip, events, _ = next(decoder.trajectories(row, 100, [700], "none"))
    assert not events and [r["end_reason"] for r in clip.rounds] == ["vad_end", "eof"]
    args.round_end = "explicit"
    _, clip, events, _ = next(
        native_decoder(args).trajectories(row, 100, [600], "incomplete")
    )
    assert (
        events[0]["confirmed_ms"] == 1356
        and clip.rounds[0]["end_reason"] == "confirmed"
    )
    args.round_end = "silero"
    # No detected start: the recording remains in the evaluation with zero events.
    silent = dict(row, silero_marks=[], speech_resumed_ms=[], round_audio_codes={})
    _, clip, events, _ = next(decoder.trajectories(silent, 100, [240], "incomplete"))
    assert not clip.states and not events and not clip.rounds
    with pytest.raises(ValueError, match="round-local GLM"):
        next(decoder.trajectories(dict(row, round_audio_codes={}), 100, [240], "none"))
    args.segment_mode = "silero-start"
    _, clip, _, _ = next(
        native_decoder(args).trajectories(row, 100, [240], "incomplete")
    )
    assert len(clip.rounds) == 1 and clip.rounds[0]["end_reason"] == "eof"


@torch.no_grad()
def test_live_speaking_edges_and_rollback_replay_original_flags():
    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    decoder = NativeBlockDecoder(model, 100, raw_complete_threshold=0.5)
    stream = StateStream(400, decoder=decoder, reset_on_confirm=True)
    gate = SileroStartGate()
    frame = np.zeros(512, dtype=np.float32)
    first = gate.push(frame, 0.8)
    assert stream.accept_vad(first, start_on_silero=True) == (0, [])
    pair = torch.tensor([model.config.soulx_layout["audio_token_ids"][:2]])
    calls = []
    orig = decoder.push

    def push(pair, *, speaking=False):
        calls.append(speaking)
        return orig(pair, speaking=speaking)

    decoder.push = push
    model.state_head.weight.zero_()  # raw argmax idle, positive bias selects complete
    for _ in range(5):
        stream.accept_vad(gate.push(frame, 0.8))
    stream.push(pair, 200)
    # Sustained voice in a full frame does not count as another resumption.
    stream.accept_vad(gate.push(frame, 0.8))
    assert stream.deadline_ms == 600
    stream.accept_vad(gate.push(frame, 0.1))
    for _ in range(3):
        stream.accept_vad(gate.push(frame, 0.1))
    stream.push(pair, 360)
    stream.accept_vad(gate.push(frame, 0.8))
    assert calls == [True, False, False] and stream.deadline_ms is None
    stream.end_segment()
    assert decoder.cache is None and decoder.previous.item() == -1


def test_external_fsm_table_and_vad_vs_segment_gate(tmp_path):
    from soulx_swift.data import STATES
    from soulx_swift.turns import allowed_state_mask

    table = {name: list(STATES) for name in STATES}
    table["nonidle"] = ["idle", "backchannel"]
    mask = allowed_state_mask(table)
    logits = torch.tensor([[4.0, 0.0, 3.0, 0.0, 1.0]])
    assert next_states(logits, torch.tensor([1]), 5, allowed_next=mask).item() == 0
    with pytest.raises(ValueError, match="all five"):
        allowed_state_mask({"idle": ["idle"]})
    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    layout = model.config.soulx_layout
    ids = torch.tensor([layout["header_token_ids"] + layout["audio_token_ids"][:2]])
    with torch.no_grad():
        hidden = model.model(ids).last_hidden_state[0, -1]
        model.state_head.weight.zero_()
        model.state_head.weight[COMPLETE].copy_(hidden / hidden.square().sum())
    args = options(tmp_path, model)
    args.segment_mode = "continuous"
    args.raw_complete_threshold = 0.5
    table_path = tmp_path / "fsm.json"
    table_path.write_text(json.dumps(table))
    args.fsm_table = table_path
    row = {
        "id": "p",
        "observed_until_ms": 160,
        "audio_codes": [[0, 1]],
        "silero_marks": [
            {"frame_end_ms": 32, "voiced": True, "start_ms": 0, "end": False},
            {"frame_end_ms": 96, "voiced": False, "start_ms": None, "end": False},
        ],
    }
    _, clip, events, _ = next(
        native_decoder(args).trajectories(row, 1.5, [0], "incomplete")
    )
    assert clip.states == [COMPLETE] and len(events) == 1
    args.speaking_source = "segment"
    _, clip, events, _ = next(
        native_decoder(args).trajectories(row, 1.5, [0], "incomplete")
    )
    assert clip.states == [1] and clip.suppressed_raw_complete == [0] and not events


@torch.no_grad()
def test_frame_driven_live_and_cached_replay_confirm_same_rounds(tmp_path):
    row = prepared_row(tmp_path)
    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    args = options(tmp_path, model)
    _, _, cached, _ = next(
        native_decoder(args).trajectories(row, 100, [240], "incomplete")
    )
    live = StateStream(
        240, decoder=NativeBlockDecoder(model, 100), reset_on_confirm=True
    )
    gate = SileroStartGate()
    vad = TwoOnsets()
    vad.reset_states()
    silence = np.zeros(512, dtype=np.float32)
    ids = torch.tensor(model.config.soulx_layout["audio_token_ids"])
    published = []
    # This host only learns each VAD frame and GLM block when their audio arrives.
    for now in range(0, 1921, 4):
        if now and now % 32 == 0:
            mark = gate.push(silence, vad(silence, 16000))
            opened, events = live.accept_vad(
                mark, start_on_silero=True, end_on_silence=True
            )
            published.extend(events)
            if opened is not None:
                detected = now
                local_codes = row["round_audio_codes"][str(int(opened * 16))]
        if live.segment_active:
            published.extend(live.advance(now))
        while live.segment_active and live.block_index < len(local_codes):
            i = live.block_index
            cutoff = min(live.start_ms + (i + 1) * 160 + 40, 1920)
            if cutoff > now:
                break
            warmup = live.start_ms + (i + 1) * 160 <= detected - 32
            _, _, _, events = live.push(
                ids[local_codes[i]].reshape(1, 2),
                now,
                warmup=warmup,
                speaking=False if cutoff < detected else live.speaking,
            )
            published.extend(events)
    assert len(published) == 2
    assert published == [
        {k: v for k, v in event.items() if k not in ("trajectory_index", "round_index")}
        for event in cached
    ]


def test_allowed_candidate_softmax_and_idle_finalize():
    from soulx_swift.turns import BACKCHANNEL, IDLE, INCOMPLETE, NONIDLE

    prev = torch.tensor([NONIDLE])
    logits = torch.tensor([[12.0, 1.0, 0.0, 1.0, -5.0]])
    mask = torch.ones((5, 5), dtype=torch.bool)
    mask[NONIDLE, [IDLE, BACKCHANNEL]] = False

    def decide(raw, **kwargs):
        return next_states(
            raw, prev, finalize_mode="allowed", allowed_next=mask, **kwargs
        ).item()

    # A forbidden raw winner and +1.5 bias produce an allowed complete candidate.
    allowed_p = torch.tensor([1.0, 1.5, 1.0]).softmax(0)[1].item()
    assert (
        decide(
            logits, complete_bias=1.5, speaking=True, raw_complete_threshold=allowed_p
        )
        == NONIDLE
    )
    assert (
        decide(
            logits,
            complete_bias=1.5,
            speaking=True,
            raw_complete_threshold=allowed_p - 0.001,
        )
        == COMPLETE
    )
    assert decide(logits, complete_bias=1.5, speaking=False) == COMPLETE
    # Removing competitors changes confidence even while the raw five logits stay fixed.
    mask[NONIDLE, INCOMPLETE] = False
    assert decide(logits, complete_bias=1.5, speaking=True) == COMPLETE
    mask[:] = True
    weak_idle = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
    idle_p = weak_idle.softmax(-1)[0, IDLE].item()
    assert decide(weak_idle, idle_threshold=idle_p) == NONIDLE
    assert decide(weak_idle, idle_threshold=idle_p - 0.001) == IDLE
    assert decide(weak_idle, speaking=True) == IDLE
    mask[NONIDLE, NONIDLE] = False
    assert decide(weak_idle) == IDLE
    assert decide(torch.tensor([[0.0, 0.0, 0.0, 0.0, 2.0]])) == BACKCHANNEL


def test_posthoc_live_timer_never_resets_another_round():
    resets = []
    stream = StateStream(
        240, hold_scope="posthoc", reset_decoder=lambda: resets.append(True)
    )
    stream.start_segment()
    stream.observe(COMPLETE, 200)
    stream.advance(260)
    stream.end_segment(reason="vad_end")
    assert len(resets) == 2 and stream.deadline_ms == 440
    # An explicit host start can open a new decoder without a speech onset.
    stream.start_segment(100)
    events = stream.advance(440)
    assert events[0]["round_index"] == 0 and events[0]["confirmed_ms"] == 440
    assert stream.segment_active and len(resets) == 3 and not stream.run_confirmed
    assert stream.deadline_ms is None
    with pytest.raises(ValueError, match="Post-hoc"):
        StateStream(240, hold_scope="posthoc", cancel_feedback="incomplete")


@pytest.mark.parametrize("eof,expected", [(439, "drop"), (440, "confirm")])
def test_posthoc_eof_without_active_decoder(eof, expected):
    trace = []
    stream = StateStream(240, hold_scope="posthoc", on_transition=trace.append)
    stream.start_segment()
    stream.observe(COMPLETE, 200)
    stream.advance(300)
    stream.end_segment(reason="vad_end")
    events = stream.advance(eof)
    stream.end_segment(reason="eof")
    assert [t["kind"] for t in trace] == ["candidate", expected]
    assert trace[-1]["at_ms"] == eof and stream.deadline_ms is None
    assert bool(events) == (expected == "confirm")


def test_posthoc_across_vad_end_onset_and_eof(tmp_path):
    row = prepared_row(tmp_path, round_end="explicit")
    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    args = options(tmp_path, model)
    args.round_end = "silero"
    args.hold_scope = "posthoc"
    decoder = native_decoder(args)
    paths = list(decoder.trajectories(row, 100, [0, 600, 716], "none"))
    _, base, immediate, _ = paths[0]
    _, clip, events, trace = paths[1]
    _, exact, cancelled, cancel_trace = paths[2]
    assert base.states == clip.states == exact.states
    assert base.availability_ms == clip.availability_ms == exact.availability_ms
    assert len(immediate) == 2 and base.rounds == clip.rounds == exact.rounds
    assert (
        clip.rounds[0]["end_ms"] == 1120 and clip.rounds[0]["end_reason"] == "vad_end"
    )
    assert [(e["round_index"], e["event_ms"], e["confirmed_ms"]) for e in events] == [
        (0, 596, 1356)
    ]
    assert [
        t["round_index"] for t in trace if t["kind"] == "drop" and t["reason"] == "eof"
    ] == [1]
    assert not cancelled
    cancel = next(t for t in cancel_trace if t["kind"] == "cancel")
    assert (cancel["at_ms"], cancel["deadline_ms"], cancel["round_index"]) == (
        1472,
        1472,
        0,
    )
    assert "feedback_state_id" not in cancel
    assert cancel["trajectory_index"] == immediate[0]["trajectory_index"]


def test_eval_inherits_explicit_code_end_and_records_effective_policy(tmp_path):
    row = prepared_row(tmp_path, round_end="explicit")
    args = options(tmp_path, SoulXQwen3ForStatePrediction(tiny_config()).eval())
    args.hold_ms = [600]
    args.event_time = "confirmed"
    args.finalize_mode = "allowed"
    args.speaking_source = "segment"
    args.data.write_text(
        "\n".join(json.dumps(r) for r in (row, dict(row, id="neg", label="incomplete")))
    )
    decoder = native_decoder(args)
    # The report describes the policy bound to this decoder, including defaults.
    args.raw_complete_threshold = 0.1
    run(args, decoder)
    summary = json.loads((args.output / "summary.json").read_text())
    assert summary["round_end"] == "explicit" and summary["round_end_counts"] == {
        "explicit": 2
    }
    assert (
        summary["raw_complete_threshold"] == 0.5 and summary["idle_threshold"] == 0.75
    )
    folder = args.output / "pred_b100_h600"
    trace = json.loads((folder / "turn_trace.jsonl").read_text().splitlines()[0])
    prediction = json.loads((folder / "zh.jsonl").read_text().splitlines()[0])
    assert prediction["first_complete_ms"] == 1356
    assert (
        trace["round_end"] == "explicit"
        and trace["rounds"][0]["end_reason"] == "confirmed"
    )
    first = next(t for t in trace["transitions"] if t["kind"] == "candidate")
    assert first["decision"]["allowed_candidate_probability"] > 0.99


def test_weak_allowed_candidate_is_fed_to_next_block_and_traced(tmp_path):
    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    with torch.no_grad():
        model.state_head.weight.zero_()
    args = options(tmp_path, model)
    args.segment_mode = "continuous"
    args.finalize_mode = "allowed"
    args.speaking_source = "segment"
    decode = native_decoder(args)
    inputs = []
    hook = decode.model.register_forward_pre_hook(
        lambda model, args, kwargs: inputs.append(kwargs["input_ids"].tolist()),
        with_kwargs=True,
    )
    row = {"id": "weak", "audio_codes": [[0, 1], [0, 1]], "observed_until_ms": 320}
    try:
        _, clip, events, _ = next(decode.trajectories(row, 0.1, [0], "none"))
    finally:
        hook.remove()
    assert clip.states == [1, 1] and not events
    assert inputs[1][0][0] == model.config.soulx_layout["state_token_ids"][1]
    assert [item["trajectory_index"] for item in clip.finalize_overrides] == [0, 1]
    assert all(
        item["candidate"] == "complete"
        and item["speaking"]
        and item["allowed_probability"] < 0.5
        for item in clip.finalize_overrides
    )


@torch.no_grad()
def test_candidate_reset_uses_finalized_state_and_clears_live_kv():
    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    model.state_head.weight.zero_()
    decoder = NativeBlockDecoder(model, 0.1, finalize_mode="allowed")
    pair = torch.tensor([model.config.soulx_layout["audio_token_ids"][:2]])
    stream = StateStream(
        240, decoder=decoder, hold_scope="posthoc", reset_on_candidate=True
    )
    stream.start_segment()
    state, _, _, _ = stream.push(pair, 200, warmup=True, speaking=False)
    assert (
        state.item() == COMPLETE
        and stream.segment_active
        and stream.deadline_ms is None
    )
    state, _, _, _ = stream.push(pair, 360, speaking=True)
    assert state.item() == 1 and stream.segment_active and decoder.cache is not None
    state, _, reported, events = stream.push(pair, 520, speaking=False)
    assert state.item() == COMPLETE and reported == 1 and not events
    assert not stream.segment_active and stream.end_reason == "model_complete"
    assert decoder.cache is None and decoder.previous.item() == -1
    assert stream.deadline_ms == 760
    assert stream.advance(760) == [
        {
            "block_index": 2,
            "event_ms": 360,
            "available_ms": 520,
            "round_index": 0,
            "deadline_ms": 760,
            "confirmed_ms": 760,
        }
    ]


def test_candidate_reset_posthoc_rounds_preserve_first_candidate_and_product_clock(
    tmp_path,
):
    row = prepared_row(tmp_path, round_end="explicit")
    args = options(tmp_path, SoulXQwen3ForStatePrediction(tiny_config()).eval())
    args.round_end = "silero"
    args.hold_scope = "posthoc"
    args.cancel_feedback = "none"
    args.finalize_mode = "allowed"
    args.speaking_source = "segment"
    args.trace_blocks = True
    args.event_time = "confirmed"
    args.event_offset_ms = 0
    args.hold_ms = [0, 240, 716]
    _, baseline, _, _ = next(native_decoder(args).trajectories(row, 100, [240], "none"))
    args.reset_on_candidate = True
    args.data.write_text(
        "\n".join(json.dumps(r) for r in (row, dict(row, id="neg", label="incomplete")))
    )
    run(args, native_decoder(args))

    def read(hold, name):
        return json.loads(
            (args.output / f"pred_b100_h{hold}" / name).read_text().splitlines()[0]
        )

    trace = read(240, "turn_trace.jsonl")
    summary = json.loads((args.output / "summary.json").read_text())
    assert summary["reset_on_candidate"]
    assert summary["diagnostics"]["b100_h240"]["neg_first_confirm_timing"][
        "incomplete"
    ]["from_first_candidate"] == {"count": 1, "known": 1, "unknown": 0}
    assert trace["reset_on_candidate"] and trace["blocks"][:4] == baseline.blocks[:4]
    assert [r["end_reason"] for r in trace["rounds"]] == ["model_complete"] * 2
    assert [r["end_ms"] for r in trace["rounds"]] == [756, 1620]
    assert [r["end_ms"] for r in baseline.rounds] != [756, 1620]
    assert (
        trace["blocks"]
        == read(0, "turn_trace.jsonl")["blocks"]
        == read(716, "turn_trace.jsonl")["blocks"]
    )
    block = trace["blocks"][4]
    assert (
        block["round_index"],
        block["block_index"],
        block["previous_state_id"],
        block["warmup"],
    ) == (1, 0, -1, True)
    assert len(block["audio_token_ids"]) == 2 and len(block["raw_logits"]) == 5
    assert block["candidate_prob_before_bias"] < block["candidate_prob_after_bias"]
    assert read(0, "zh.jsonl")["first_complete_ms"] == 756
    assert read(240, "zh.jsonl")["first_complete_ms"] == 996
    late = read(716, "turn_trace.jsonl")
    assert [
        (e["kind"], e["round_index"], e["at_ms"])
        for e in late["transitions"]
        if e["kind"] != "candidate"
    ] == [("cancel", 0, 1472), ("drop", 1, 1920)]


def test_later_round_confirmation_is_not_counted_as_first_candidate():
    from soulx_swift.turn_diagnostics import annotate_transitions

    records = [
        {
            "kind": kind,
            "block_index": 0,
            "trajectory_index": idx,
            "event_ms": 160 * idx,
            "at_ms": at,
        }
        for kind, idx, at in [
            ("candidate", 0, 200),
            ("cancel", 0, 240),
            ("candidate", 4, 840),
            ("confirm", 4, 1080),
        ]
    ]
    annotate_transitions(records, {}, None, None)
    assert records[-1]["from_first_candidate"] is False


def test_force_first_nonidle_only_overrides_initial_idle_when_allowed():
    from soulx_swift.turns import BACKCHANNEL, IDLE, NONIDLE

    idle_logits = torch.tensor([[8.0, 0.0, 0.0, 0.0, 0.0]])
    bc_logits = torch.tensor([[0.0, 0.0, 0.0, 0.0, 8.0]])
    first = torch.tensor([-1])
    later = torch.tensor([IDLE])
    assert next_states(idle_logits, first, force_first_nonidle=False).item() == IDLE
    assert next_states(idle_logits, first, force_first_nonidle=True).item() == NONIDLE
    assert next_states(idle_logits, later, force_first_nonidle=True).item() == IDLE
    assert (
        next_states(
            idle_logits,
            first,
            finalize_mode="allowed",
            idle_threshold=0.0,
            force_first_nonidle=True,
        ).item()
        == NONIDLE
    )
    assert next_states(bc_logits, first, force_first_nonidle=True).item() == BACKCHANNEL
    mask = torch.ones((5, 5), dtype=torch.bool)
    mask[0, NONIDLE] = False
    assert (
        next_states(
            idle_logits, first, allowed_next=mask, force_first_nonidle=True
        ).item()
        == IDLE
    )


@torch.no_grad()
def test_cancel_while_voiced_cancels_sustained_speech_and_matches_live_vs_cached(
    tmp_path,
):
    trace = []
    stream = StateStream(
        240,
        hold_scope="posthoc",
        cancel_while_voiced=True,
        on_transition=trace.append,
    )
    stream.start_segment(0)
    stream.accept_vad({"frame_end_ms": 64, "voiced": True, "start_ms": 0, "end": False})
    # Candidate emitted mid-speech while voiced=True (no new rising edge at 200ms).
    reported, events = stream.observe(COMPLETE, 200)
    assert reported == 1 and not events and stream.deadline_ms is None
    assert [(t["kind"], t["reason"], t["at_ms"]) for t in trace] == [
        ("candidate", None, 200),
        ("cancel", "voiced", 200),
    ]
    # Once voice ends, a later complete confirms normally after hold_ms.
    stream.accept_vad(
        {"frame_end_ms": 320, "voiced": False, "start_ms": None, "end": False}
    )
    stream.observe(1, 360)
    stream.observe(COMPLETE, 520)
    confirmed = stream.advance(760)
    assert len(confirmed) == 1 and confirmed[0]["confirmed_ms"] == 760

    # End-to-end eval summary records both new flags and supports config/fsm_5class.json.
    row = prepared_row(tmp_path, round_end="explicit")
    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    args = options(tmp_path, model)
    args.round_end = "explicit"
    args.hold_scope = "posthoc"
    args.cancel_feedback = "none"
    args.finalize_mode = "allowed"
    args.raw_complete_threshold = 0.0
    args.force_first_nonidle = True
    args.cancel_while_voiced = True
    args.event_time = "confirmed"
    args.event_offset_ms = 0
    args.data.write_text(
        "\n".join(json.dumps(r) for r in (row, dict(row, id="neg", label="incomplete")))
    )
    run(args, native_decoder(args))
    summary = json.loads((args.output / "summary.json").read_text())
    assert summary["force_first_nonidle"] is True
    assert summary["cancel_while_voiced"] is True
