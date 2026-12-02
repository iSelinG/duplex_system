"""Batch evaluation client for the state-timeline API.

Reads a JSONL manifest, uploads each WAV, and writes a self-describing run
directory:

    results/<run_id>/
      run_manifest.json   # endpoint, model/config, manifest, mode
      states.jsonl        # one line per 160 ms state (sample_id + state fields)
      turns.jsonl         # one line per confirmed/cancelled/dropped turn
      samples.jsonl       # one line per sample with counts and timing
      summary.json        # aggregate counts and latency percentiles

Manifest fields accepted (first match wins):
    id / sample_id
    audio / audio_path
    label / gold_state / cls

Relative audio paths are resolved against the manifest's directory.

Usage:
    python serving/eval_client.py \
      --manifest manifests/eval.jsonl \
      --url http://127.0.0.1:8002 \
      --output results/my_eval

    # batch mode (single JSON response per sample) instead of NDJSON
    python serving/eval_client.py --mode batch ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if isinstance(row, dict):
                rows.append(row)
    return rows


def sample_id(row: dict[str, Any], index: int) -> str:
    value = row.get("id") or row.get("sample_id") or row.get("name")
    return str(value) if value else f"sample_{index:05d}"


def audio_path(row: dict[str, Any], manifest_dir: Path) -> Path:
    value = row.get("audio") or row.get("audio_path") or row.get("wav")
    if not value:
        raise ValueError("manifest row has no audio/audio_path field")
    path = Path(str(value))
    return path if path.is_absolute() else (manifest_dir / path).resolve()


def label(row: dict[str, Any]) -> Optional[str]:
    value = row.get("label") or row.get("gold_state") or row.get("cls")
    return str(value) if value is not None else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def post_batch(url: str, wav: Path) -> dict[str, Any]:
    with wav.open("rb") as stream:
        response = requests.post(
            url.rstrip("/") + "/v1/turn",
            files={"audio": (wav.name, stream, "audio/wav")},
            timeout=300,
        )
    response.raise_for_status()
    return response.json()


def post_stream(url: str, wav: Path, sid: str) -> tuple[list[dict], list[dict], dict]:
    states: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    done: dict[str, Any] = {}
    with wav.open("rb") as stream:
        with requests.post(
            url.rstrip("/") + "/v1/turn/stream",
            params={"sample_id": sid},
            files={"audio": (wav.name, stream, "audio/wav")},
            stream=True,
            timeout=300,
        ) as response:
            response.raise_for_status()
            for raw in response.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                message = json.loads(raw)
                kind = message.get("type")
                if kind == "state":
                    states.append(message)
                elif kind == "turn":
                    turns.append(message)
                elif kind == "done":
                    done = message
                elif kind == "error":
                    raise RuntimeError(message.get("detail") or message.get("error"))
    return states, turns, done


def percentile(values: list[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))
    return round(ordered[index], 1)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8002")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("stream", "batch"), default="stream")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    rows = read_jsonl(manifest_path)
    rows = rows[args.offset :]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("manifest selected no samples")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    try:
        config = requests.get(args.url.rstrip("/") + "/v1/config", timeout=30).json()
    except Exception as exc:  # noqa: BLE001 - metadata is best-effort
        config = {"error": str(exc)}

    all_states: list[dict[str, Any]] = []
    all_turns: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    state_totals: Counter[str] = Counter()
    turn_totals: Counter[str] = Counter()
    by_label: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "confirmed": 0, "state_counts": Counter(), "turn_counts": Counter()}
    )
    processing: list[float] = []
    errors: list[dict[str, str]] = []

    started = time.perf_counter()
    for index, row in enumerate(rows):
        sid = sample_id(row, index + args.offset)
        wav = audio_path(row, manifest_path.parent)
        item_label = label(row)
        try:
            if args.mode == "batch":
                result = post_batch(args.url, wav)
                states = result.get("states", [])
                turns = result.get("turns", [])
                done = result
            else:
                states, turns, done = post_stream(args.url, wav, sid)
            error = None
        except Exception as exc:  # noqa: BLE001 - keep the batch going
            states, turns, done, error = [], [], {}, f"{type(exc).__name__}: {exc}"
            errors.append({"sample_id": sid, "error": error})
            print(f"[{index + 1}/{len(rows)}] {sid}: ERROR {error}")
        else:
            print(
                f"[{index + 1}/{len(rows)}] {sid}: "
                f"states={len(states)} turns={len(turns)}"
            )

        for state in states:
            all_states.append({"sample_id": sid, **state})
        for turn in turns:
            all_turns.append({"sample_id": sid, **turn})

        state_counts = Counter(state.get("state") for state in states)
        turn_counts = Counter(turn.get("state") for turn in turns)
        state_totals.update(state_counts)
        turn_totals.update(turn_counts)
        if item_label is not None:
            entry = by_label[item_label]
            entry["n"] += 1
            entry["confirmed"] += int(turn_counts.get("complete", 0) > 0)
            entry["state_counts"].update(state_counts)
            entry["turn_counts"].update(turn_counts)

        elapsed = done.get("processing_ms") if isinstance(done, dict) else None
        if isinstance(elapsed, (int, float)):
            processing.append(float(elapsed))

        sample_rows.append(
            {
                "sample_id": sid,
                "audio": str(wav),
                "audio_sha256": sha256(wav) if wav.is_file() else None,
                "label": item_label,
                "audio_ms": done.get("audio_ms") if isinstance(done, dict) else None,
                "observed_until_ms": done.get("observed_until_ms") if isinstance(done, dict) else None,
                "state_counts": dict(sorted(state_counts.items())),
                "turn_counts": dict(sorted(turn_counts.items())),
                "first_confirm_ms": (done.get("summary") or {}).get("first_confirm_ms")
                if isinstance(done, dict)
                else None,
                "processing_ms": elapsed,
                "error": error,
            }
        )

    wall_s = time.perf_counter() - started
    summary = {
        "run_id": output.name,
        "manifest": str(manifest_path),
        "endpoint": args.url,
        "mode": args.mode,
        "n_samples": len(sample_rows),
        "n_errors": len(errors),
        "confirmed_samples": sum(1 for row in sample_rows if row["turn_counts"].get("complete")),
        "state_counts": dict(sorted(state_totals.items())),
        "turn_counts": dict(sorted(turn_totals.items())),
        "by_label": {
            name: {
                "n": entry["n"],
                "confirmed": entry["confirmed"],
                "state_counts": dict(sorted(entry["state_counts"].items())),
                "turn_counts": dict(sorted(entry["turn_counts"].items())),
            }
            for name, entry in sorted(by_label.items())
        },
        "processing_ms": {
            "mean": round(sum(processing) / len(processing), 1) if processing else None,
            "p50": percentile(processing, 0.50),
            "p90": percentile(processing, 0.90),
        },
        "wall_s": round(wall_s, 3),
        "errors": errors,
    }

    write_jsonl(output / "states.jsonl", all_states)
    write_jsonl(output / "turns.jsonl", all_turns)
    write_jsonl(output / "samples.jsonl", sample_rows)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "run_manifest.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "endpoint": args.url,
                "manifest": str(manifest_path),
                "mode": args.mode,
                "sample_count": len(sample_rows),
                "service_config": config,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
