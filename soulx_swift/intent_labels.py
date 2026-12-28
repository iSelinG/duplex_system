"""Derive and audit weak turn-intent targets from existing five-state rows."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .convert_data import iter_rows
from .data import BACKCHANNEL_CLASS as BC
from .data import COMPLETE_CLASS as COMPLETE
from .data import IDLE_CLASS as IDLE
from .data import INCOMPLETE_CLASS as INCOMPLETE
from .data import NONIDLE_CLASS as NONIDLE
from .data import STATES, encode_sequence, row_sequence

IGNORE = -100
INTENT_VERSION = 2


def _derive_targets(source, run_counts=None, *, version=INTENT_VERSION):
    """Derive four-state and intent labels from trusted five-state blocks.

    Only a directly observed endpoint anchors a run. V2 includes the first
    voiced block. V1 masked it. An initial BC prefix in BC...N...C/I is
    ambiguous, so use only the N suffix.
    A mask ends a run. Never borrow evidence from beyond it or from another
    row. Future states determine weak targets only, never input features.
    """
    if version not in (1, 2):
        raise ValueError("Unsupported turn intent label version")
    skip = int(version == 1)
    intent = [IGNORE] * len(source)
    # An incomplete turn retains the floor through its pause. C itself is
    # positive and releases the floor for subsequent idle blocks.
    pause_target = 0
    k = 0
    while k < len(source):
        if source[k] not in (BC, NONIDLE):
            if source[k] == IDLE:
                if version == 2:
                    intent[k] = pause_target
            else:
                # Never infer ownership across missing labels or orphan endpoints.
                pause_target = IGNORE
            k += 1
            continue
        start = k
        while k < len(source) and source[k] == BC:
            k += 1
        ordinary = k
        while k < len(source) and source[k] in (BC, NONIDLE):
            k += 1
        # k is the first block after a contiguous voiced stretch.
        pause_target = IGNORE
        if k == len(source):
            kind = "open_eof"
        elif source[k] == IGNORE:
            kind = "masked_boundary"
        elif ordinary == k and source[k] == IDLE:
            kind = "backchannel"
            pause_target = 0
            intent[start + skip : k + 1] = [0] * (k + 1 - start - skip)
        elif (
            ordinary < k
            and source[k] in (COMPLETE, INCOMPLETE)
            and BC not in source[ordinary:k]
        ):
            kind = ("bc_prefix_" if ordinary > start else "") + STATES[source[k]]
            intent[ordinary + skip : k + 1] = [1] * (k + 1 - ordinary - skip)
            pause_target = int(source[k] == INCOMPLETE)
            k += 1  # The endpoint belongs to this run, not the following pause.
        else:
            kind = "ambiguous"
        if run_counts is not None:
            run_counts[kind] += 1
    return [NONIDLE if s == BC else s for s in source], intent


def apply_intent_labels(encoded, layout, *, version=INTENT_VERSION):
    """Convert one unpadded encode_sequence result in place, before collation."""
    ids, labels = encoded["input_ids"], encoded["labels"]
    if "intent_targets" in encoded:
        raise ValueError("Turn intent was already derived for this row")
    if len(ids) != len(labels) or len(ids) < 5 or (len(ids) - 2) % 3:
        raise ValueError("Expected header + N complete audio/audio/state blocks")
    state_ids = layout["state_token_ids"]
    labels[4::3], intent = _derive_targets(labels[4::3], version=version)
    # No BC history in teacher forcing, including masked history positions.
    for pos in range(4, len(ids), 3):
        if ids[pos] == state_ids[BC]:
            ids[pos] = state_ids[NONIDLE]
    encoded["intent_targets"] = [IGNORE] * len(ids)
    encoded["intent_targets"][4::3] = intent
    return encoded


def _source_states(row, layout):
    if any(k in row for k in ("sequence", "text", "messages")):
        if layout is None:
            raise ValueError("--model is required for tokenized rows")
        encoded = encode_sequence(
            row_sequence(row), layout, block_loss_mask=row.get("block_loss_mask")
        )
        return encoded["labels"][4::3]
    # The labeling pipeline can also be audited before GLM tokenization.
    source = row["state_label_ids"]
    if tuple(row.get("state_order", STATES)) != STATES or any(
        type(s) is not int or (s != IGNORE and s not in range(len(STATES)))
        for s in source
    ):
        raise ValueError("Expected canonical five-state labels or -100")
    if row.get("block_count", len(source)) != len(source):
        raise ValueError("Block count and state_label_ids disagree")
    mask = row.get("block_loss_mask")
    if mask is not None and (
        any(type(m) is not int for m in mask)
        or mask != [int(s != IGNORE) for s in source]
    ):
        raise ValueError("Mask and state_label_ids disagree")
    return source


def audit_intent(path, layout=None, examples=3, *, version=INTENT_VERSION):
    """Stream the training conversion without loading model weights or writing rows."""
    counts, runs = Counter(), Counter()
    by_source = {name: Counter() for name in (*STATES, "unknown")}
    preview = []
    samples = no_intent = max_tokens = 0
    for samples, row in enumerate(iter_rows(path), 1):
        try:
            source = _source_states(row, layout)
            if all(y == IGNORE for y in source):
                raise ValueError("No trusted state targets")
            states, targets = _derive_targets(source, runs, version=version)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:row {samples}: {exc}") from exc
        max_tokens = max(max_tokens, 2 + 3 * len(source))
        no_intent += all(y == IGNORE for y in targets)
        for state, target in zip(source, targets):
            name = "unknown" if state == IGNORE else STATES[state]
            by_source[name][target] += 1
            counts[target] += 1
        if len(preview) < examples:
            preview.append(
                {
                    "row": samples,
                    "source": source,
                    "state": states,
                    "intent": targets,
                }
            )
    if not samples:
        raise ValueError(f"Empty dataset: {path}")

    def summary(counter):
        return {
            "positive": counter[1],
            "negative": counter[0],
            "masked": counter[IGNORE],
        }

    return {
        "intent_version": version,
        "samples": samples,
        "samples_without_intent": no_intent,
        "max_tokens": max_tokens,
        "blocks": sum(counts.values()),
        "intent": summary(counts),
        "by_source_state": {k: summary(v) for k, v in by_source.items()},
        "runs": dict(runs),
        "examples": preview,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", type=Path, help="Required for GLM tokenized rows")
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args()
    layout, version = None, INTENT_VERSION
    if args.model:
        config = json.loads((args.model / "config.json").read_text())
        layout = config["soulx_layout"]
        version = config.get("soulx_intent", {}).get("version", INTENT_VERSION)
    print(
        json.dumps(
            audit_intent(args.input, layout, args.examples, version=version), indent=2
        )
    )


if __name__ == "__main__":
    main()
