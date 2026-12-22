"""Build a portable EasyTurn-zh evaluation bundle from the archived 800-clip API run."""

import argparse
import hashlib
import json
import tempfile
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .block_clock import BLOCK_MS
from .eval_easyturn import ARCHIVE_WINDOW_MS, first_event, read_rows
from .vad_start import silero_timeline


def index(rows):
    result = {row["id"]: row for row in rows}
    if len(rows) != len(result):
        raise ValueError("Duplicate recording IDs in archive")
    return result


def sha(data):
    return hashlib.sha256(data).hexdigest()


def vad_marks(pcm, vad):
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    return silero_timeline((audio[i : i + 512] for i in range(0, len(audio), 512)), vad)


def archived_events(result, samples):
    events = []
    for entry in result["events"]:
        if entry["status"] == 13:
            start, length = entry["startframe"], entry["len"]
            if (
                start < 0
                or length <= 0
                or length % 2
                or start * 320 + length > samples * 2
            ):
                raise ValueError(f"{result['id']}: invalid labelled audio block")
            events.append((start, {"event_ms": start * 10 + length / 32}))
    return [event for _, event in sorted(events, key=lambda item: item[0])]


def write_jsonl(f, row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def export(archive, out, vad):
    source = json.loads((archive / "manifest.json").read_text())
    samples = index(source["samples"])
    sessions = index(read_rows(archive / "sample_results.jsonl"))
    pos = index(
        read_rows(
            archive / "take_turn_audio_block_end_vs_strict_silero/sample_results.jsonl"
        )
    )
    neg = index(read_rows(archive / "hold_policy_and_examples/negative_samples.jsonl"))
    receipt = index(
        read_rows(
            archive
            / "take_turn_first13_last_prob_gt05_minus150_plus600/sample_results.jsonl"
        )
    )
    hashes = index(
        read_rows(archive / "silero_complete_wait_sr16000_w512_t05/endpoints.jsonl")
    )
    counts = Counter(s["label"] for s in samples.values())
    if (
        counts != {"complete": 300, "wait": 100, "incomplete": 300, "backchannel": 100}
        or samples.keys() != sessions.keys()
        or pos.keys() & neg.keys()
        or pos.keys() | neg.keys() != samples.keys()
        or receipt.keys() != hashes.keys()
        or hashes.keys() != pos.keys()
    ):
        raise ValueError(
            "Archive populations differ from the EasyTurn-zh 400 POS / 400 NEG contract"
        )
    (out / "audio").mkdir()
    outcomes, shifts, receipt_changes = Counter(), Counter(), 0
    breakdown = Counter()
    with (
        (out / "manifest.jsonl").open("w") as manifest,
        (out / "api_audio_position_outcomes.jsonl").open("w") as baseline,
        (out / "clock_audit.jsonl").open("w") as audit,
    ):
        for sid, sample in samples.items():
            if (
                Path(sid).name != sid
                or sid in (".", "..")
                or sample["language"] != "<CN>"
            ):
                raise ValueError("Invalid archive recording")
            folder = archive / "inputs" / sid
            raw = (folder / "source_16k_mono.pcm").read_bytes()
            pcm = (folder / "stream_16k_mono.pcm").read_bytes()
            if (
                not raw
                or len(raw) % 2
                or pcm != raw + bytes((-len(raw)) % 1280 + 96000)
                or sample["stream_duration_ms"] != len(pcm) / 32
            ):
                raise ValueError(f"{sid}: archive PCM or observation window differs")
            is_pos = sample["label"] in ("complete", "wait")
            if is_pos != (sid in pos):
                raise ValueError(f"{sid}: wrong evaluation stratum")
            with wave.open(str(out / "audio" / f"{sid}.wav"), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            endpoint, marks = vad_marks(pcm, vad)
            row = {
                "id": sid,
                "label": sample["label"],
                "audio": f"audio/{sid}.wav",
                "pcm_sha256": sha(pcm),
                "source_audio_end_ms": len(raw) / 32,
                "last_voiced_ms": endpoint,
                "source_subgroup": sample.get("source_subgroup"),
                "observed_until_ms": len(pcm) / 32,
                "speech_resumed_ms": [m["frame_end_ms"] for m in marks if m["voiced"]],
                "silero_marks": marks,
            }
            session = sessions[sid]
            result = json.loads(
                (archive / session["selected_attempt"] / "result.json").read_text()
            )
            if (
                result["id"] != sid
                or result["label"] != row["label"]
                or not session["success"]
                or result["errors"]
                or result["sent_frames"] != len(pcm) // 1280
            ):
                raise ValueError(f"{sid}: incomplete or mismatched selected session")
            events = archived_events(result, len(pcm) // 2)
            if is_pos:
                r = pos[sid]
                if (
                    row["pcm_sha256"] != hashes[sid]["stream_pcm_sha256"]
                    or endpoint != r["silero_strict_gt05_window_end_ms"]
                    or r["api_selected_attempt"] != session["selected_attempt"]
                    or len(events) != r["number_of_13_blocks"]
                    or (events[0]["event_ms"] if events else None)
                    != r["positions"]["block_end"]["position_ms"]
                ):
                    raise ValueError(
                        f"{sid}: endpoint, event, or waveform failed archive replay"
                    )
                row["speech_end_ms"] = endpoint
                expected = r["positions"]["block_end"]["category"]
            else:
                r = neg[sid]
                if (
                    r["selected_attempt"] != session["selected_attempt"]
                    or len(events) != r["event13_count"]
                ):
                    raise ValueError(f"{sid}: negative event count or session mismatch")
                expected = {
                    "false_interrupt_trigger": "false_interrupt",
                    "hold_no_trigger": "correct_hold",
                }[r["policy_class"]]
            actual = first_event(row, events, ARCHIVE_WINDOW_MS)
            if actual != expected:
                raise ValueError(
                    f"{sid}: archive outcome {expected} differs from replay {actual}"
                )
            outcomes[actual] += 1
            if actual == "miss":
                breakdown["late" if events else "no_event"] += 1
            shifted = first_event(row, events, ARCHIVE_WINDOW_MS, offset_ms=BLOCK_MS)
            received = (
                receipt[sid]["clocks"]["causal_receive"]["category"]
                if is_pos
                else actual
            )
            receipt_changes += received != actual
            if shifted != actual:
                shifts[f"{actual}_to_{shifted}"] += 1
            write_jsonl(manifest, row)
            write_jsonl(
                baseline,
                {
                    "id": sid,
                    "outcome": actual,
                    "event_time": "event",
                    "window_ms": ARCHIVE_WINDOW_MS,
                },
            )
            write_jsonl(
                audit,
                {
                    "id": sid,
                    "label": row["label"],
                    "speech_end_ms": row.get("speech_end_ms"),
                    "api_first_block_end_ms": events[0]["event_ms"] if events else None,
                    "outcome": actual,
                    "outcome_plus_160ms": shifted,
                    "receipt_outcome": received,
                },
            )
    return {
        "dataset_revision": source["dataset_revision"],
        "archive": archive.name,
        "window_ms": ARCHIVE_WINDOW_MS,
        "observation": "16 kHz mono PCM16, padded to 40 ms then 3000 ms of silence",
        "endpoint": "last Silero 512-sample frame with p > 0.5, frame end in ms",
        "api_position": "first status-13 block on the audio timeline, startframe * 10 + len_bytes / 32",
        "label_counts": counts,
        "outcomes": outcomes,
        "miss_breakdown": breakdown,
        "changed_on_plus_160ms": shifts,
        "changed_on_receipt_clock": receipt_changes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--silero-jit", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    vad = torch.jit.load(str(args.silero_jit), map_location="cpu").eval()
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "bundle"
        staged.mkdir()
        report = export(args.archive, staged, vad)
        report["silero_jit_sha256"] = sha(args.silero_jit.read_bytes())
        (staged / "alignment.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        staged.rename(args.output)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
