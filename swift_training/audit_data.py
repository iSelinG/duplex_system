"""Audit training targets and group leakage before comparing CE/loss ablations."""

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from training.convert_data import iter_rows
from soulx_swift.data import STATES, encode_sequence, row_sequence


def scan(path, layout, group_key=None):
    groups, identities = set(), set()
    counts, sources, tiers, policies = Counter(), Counter(), Counter(), Counter()
    samples = masked = targets = duplicates = 0
    max_tokens = 0
    transitions = [[0] * 5 for _ in STATES]
    for number, row in enumerate(iter_rows(path), 1):
        encoded = encode_sequence(
            row_sequence(row), layout, block_loss_mask=row.get("block_loss_mask")
        )
        labels = encoded["labels"][4::3]
        samples += 1
        masked += labels.count(-100)
        targets += len(labels)
        max_tokens = max(max_tokens, len(encoded["input_ids"]))
        if all(y == -100 for y in labels):
            raise ValueError(f"{path}:{number}: no trusted targets")
        counts.update(y for y in labels if y >= 0)
        for left, right in pairwise(labels):
            if left >= 0 and right >= 0:
                transitions[left][right] += 1
        if group_key:
            if not isinstance(row.get(group_key), str) or not row[group_key]:
                raise ValueError(
                    f"{path}:{number}: missing string group field {group_key}"
                )
            groups.add(row[group_key])
        for key in ("audio_sha256", "id"):
            value = row.get(key)
            if value:
                identity = (key, str(value))
                duplicates += identity in identities
                identities.add(identity)
        sources[str(row.get("source", "unknown"))] += 1
        tiers[str(row.get("label_tier", row.get("label_completion", "unknown")))] += 1
        policies[str(row.get("endpoint_silence_blocks", "unknown"))] += 1
    if not samples:
        raise ValueError(f"Empty dataset: {path}")
    return (
        {
            "samples": samples,
            "blocks": targets,
            "masked_blocks": masked,
            "max_tokens": max_tokens,
            "state_counts": {name: counts[i] for i, name in enumerate(STATES)},
            "transitions_true_by_next": transitions,
            "sources": dict(sources),
            "label_tiers": dict(tiers),
            "endpoint_silence_blocks": dict(policies),
            "duplicate_identity_keys": duplicates,
        },
        groups,
        identities,
    )


def audit(train, val, layout, group_key=None):
    train_report, train_groups, train_ids = scan(train, layout, group_key)
    val_report, val_groups, val_ids = scan(val, layout, group_key)
    overlap = sorted(train_groups & val_groups)
    identity_overlap = sorted(train_ids & val_ids)
    return {
        "train": train_report,
        "val": val_report,
        "group_key": group_key,
        "group_separation_checked": bool(group_key),
        "overlapping_groups": overlap,
        "overlapping_identity_keys": identity_overlap,
        "leakage_detected": bool(overlap or identity_overlap),
        "note": "Frequency/structure audit only; does not establish semantic label correctness or rule out near-duplicate leakage.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--group-key", help="Use original conversation/recording ID, not clip ID"
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    layout = json.loads((Path(args.model) / "config.json").read_text())["soulx_layout"]
    result = audit(args.train, args.val, layout, args.group_key)
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["leakage_detected"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
