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


def prepared_row(tmp_path):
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
    convert(source_manifest, dest, encode, 4, vad=TwoOnsets())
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
