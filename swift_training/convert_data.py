"""Validate the label contract and atomically export Swift messages JSONL."""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from soulx_swift.data import STATES, TOKEN_RE, encode_sequence, row_sequence


def iter_rows(path):
    path = Path(path)
    if path.is_dir() or path.suffix == ".parquet":
        from datasets import load_dataset

        if path.is_dir():
            yield from load_dataset(str(path), split="train", streaming=True)
        else:
            yield from load_dataset(
                "parquet", data_files=str(path), split="train", streaming=True
            )
    else:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)


def convert(input_path, output_path, layout, max_length=2048, allow_truncation=False):
    if max_length < 5:
        raise ValueError("max_length must be >= 5")
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, samples, truncated, masked = Counter(), 0, 0, 0
    fd, temporary = tempfile.mkstemp(prefix=".soulx-convert-", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as dst:
            for line_no, row in enumerate(iter_rows(input_path), 1):
                try:
                    sequence = row_sequence(row)
                    full = encode_sequence(
                        sequence, layout, block_loss_mask=row.get("block_loss_mask")
                    )
                    if len(full["input_ids"]) > max_length and not allow_truncation:
                        raise ValueError(
                            "Sample exceeds max_length; split upstream or use --allow-truncation explicitly"
                        )
                    limit = 2 + 3 * ((max_length - 2) // 3)
                    encoded = {k: v[:limit] for k, v in full.items()}
                    targets = encoded["labels"][4::3]
                    if all(y == -100 for y in targets):
                        raise ValueError(
                            "No trusted state targets remain in this sample"
                        )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{input_path}:row {line_no}: {exc}") from exc
                counts.update(y for y in targets if y != -100)
                masked += targets.count(-100)
                truncated += len(encoded["input_ids"]) < len(full["input_ids"])
                samples += 1
                tokens = [
                    t
                    for t in TOKEN_RE.findall(sequence)
                    if t not in {"<|begin_of_sentence|>", "<|end_of_sentence|>"}
                ]
                content = "".join(tokens[: len(encoded["input_ids"])])
                # Preserve grouping and provenance for leakage/label audits.
                metadata = {
                    k: row[k]
                    for k in (
                        "id",
                        "index",
                        "conversation_id",
                        "recording_id",
                        "group_id",
                        "speaker_id",
                        "audio_sha256",
                        "source",
                        "split",
                        "label_tier",
                        "label_source",
                        "label_completion",
                        "endpoint_silence_blocks",
                        "training_schema",
                        "timeline_version",
                        "sequence_policy",
                    )
                    if k in row
                }
                metadata.update(
                    block_count=len(targets),
                    block_loss_mask=[int(y != -100) for y in targets],
                )
                dst.write(
                    json.dumps(
                        {
                            **metadata,
                            "messages": [{"role": "assistant", "content": content}],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if not samples:
                raise ValueError("Input contains no samples")
            dst.flush()
            os.fsync(dst.fileno())
        os.link(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {
        "samples": samples,
        "truncated_samples": truncated,
        "masked_blocks": masked,
        "state_counts": {name: counts[i] for i, name in enumerate(STATES)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, help="SoulX JSONL, Parquet, or HF dataset directory"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--allow-truncation", action="store_true")
    args = parser.parse_args()
    layout = json.loads((Path(args.model) / "config.json").read_text()).get(
        "soulx_layout"
    )
    if layout is None:
        from transformers import AutoConfig, AutoTokenizer

        from soulx_swift.data import lm_layout

        layout = lm_layout(
            AutoTokenizer.from_pretrained(args.model),
            AutoConfig.from_pretrained(args.model),
        )
    print(
        json.dumps(
            convert(
                args.input, args.output, layout, args.max_length, args.allow_truncation
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
