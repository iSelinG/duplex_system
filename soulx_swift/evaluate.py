"""Evaluate native-table checkpoints with their predicted states fed back."""

import argparse
import json
from pathlib import Path

import torch

from .block_clock import BLOCK_MS
from .data import (
    BACKCHANNEL_CLASS,
    IDLE_CLASS,
    NONIDLE_CLASS,
    STATES,
    encode_sequence,
    row_sequence,
)
from .intent_labels import apply_intent_labels
from .model import SoulXQwen3ForStatePrediction
from .turns import IntentGate


def event_offsets(reference, predicted, state, tolerance):
    if len(reference) != len(predicted):
        raise ValueError("Reference and prediction timelines must have equal length")
    valid = [value != -100 for value in reference]

    def starts(values):
        return [
            i
            for i, value in enumerate(values)
            if valid[i]
            and value == state
            and (i == 0 or (valid[i - 1] and values[i - 1] != state))
        ]

    ref, hyp = starts(reference), starts(predicted)
    i = j = 0
    offsets = []
    while i < len(ref) and j < len(hyp):
        delta = hyp[j] - ref[i]
        if abs(delta) <= tolerance and all(
            valid[min(hyp[j], ref[i]) : max(hyp[j], ref[i]) + 1]
        ):
            offsets.append(delta)
            i, j = i + 1, j + 1
        elif delta < 0:
            j += 1
        else:
            i += 1
    return len(ref), len(hyp), offsets


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--data", required=True, help="Raw sequence JSONL or converted messages JSONL"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--dtype", choices=["float32", "bfloat16", "float16"], default="float32"
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument(
        "--event-tolerance",
        type=int,
        default=2,
        help="160 ms blocks; default +/-320 ms",
    )
    parser.add_argument("--complete-bias", type=float, default=0.0)
    parser.add_argument(
        "--finalize-mode",
        choices=("argmax", "raw"),
        default="raw",
        help="Use argmax for API labels. The legacy raw verdict applies to five states only.",
    )
    parser.add_argument("--accept-intent-threshold", type=float)
    parser.add_argument(
        "--barge-in-threshold",
        type=float,
        help="V2 floor acquisition on N/I. A single threshold also applies to C.",
    )
    parser.add_argument("--nonidle-min-complete-prob", type=float, default=0.0)
    args = parser.parse_args()
    if args.finalize_mode == "argmax" and (
        args.complete_bias or args.nonidle_min_complete_prob
    ):
        parser.error("argmax requires zero bias and no probability gate")
    if not 0 <= args.nonidle_min_complete_prob <= 1:
        parser.error("--nonidle-min-complete-prob must be in [0, 1]")
    if args.event_tolerance < 0:
        parser.error("event-tolerance must be nonnegative")
    model = (
        SoulXQwen3ForStatePrediction.from_pretrained(
            args.model, dtype=getattr(torch, args.dtype)
        )
        .to(args.device)
        .eval()
    )
    with_intent = model.intent_head is not None
    n = model.state_head.out_features
    confusion = torch.zeros(n, n, dtype=torch.long)
    intent_confusion = torch.zeros(2, 2, dtype=torch.long)
    intent_terminal = torch.zeros_like(intent_confusion)
    intent_onset = torch.zeros_like(intent_confusion)
    gate = IntentGate(
        getattr(model.config, "soulx_intent", None),
        args.accept_intent_threshold,
        args.barge_in_threshold,
    )
    intent_threshold = gate.accept if gate.accept is not None else 0.5
    teacher_confusion = torch.zeros_like(confusion)
    events = {s: {"reference": 0, "predicted": 0, "offsets": []} for s in range(1, n)}
    count = truncated = ignored = 0
    with open(args.data) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sequence = row_sequence(row)
            full = encode_sequence(
                sequence,
                model.config.soulx_layout,
                block_loss_mask=row.get("block_loss_mask"),
            )
            encoded = encode_sequence(
                sequence,
                model.config.soulx_layout,
                args.max_length,
                block_loss_mask=row.get("block_loss_mask"),
            )
            truncated += len(full["input_ids"]) > len(encoded["input_ids"])
            if with_intent:
                source = torch.tensor(encoded["labels"][4::3])
                apply_intent_labels(
                    encoded,
                    model.config.soulx_layout,
                    version=model.config.soulx_intent["version"],
                )
            ids = torch.tensor([encoded["input_ids"]], device=args.device)
            ref = encoded["labels"][4::3]
            decoded = model.closed_loop_decode(
                ids,
                args.complete_bias,
                args.nonidle_min_complete_prob,
                finalize_mode=args.finalize_mode,
                accept_intent_threshold=gate.accept,
                barge_in_threshold=gate.barge,
                return_intent=with_intent,
            )
            hyp = decoded[0][0].tolist()
            valid = torch.tensor(ref) >= 0
            ignored += (~valid).sum().item()
            confusion += torch.bincount(
                torch.tensor(ref)[valid] * n + torch.tensor(hyp)[valid], minlength=n * n
            ).reshape(n, n)
            out = model(ids, use_cache=False)
            teacher_logits = out.logits[0, 3::3]
            if with_intent:
                target = torch.tensor(encoded["intent_targets"][4::3])
                pair = target * 2 + (decoded[2][0].cpu() >= intent_threshold).long()
                supervised = target >= 0
                previous = torch.cat([source.new_tensor([-1]), source[:-1]])
                # Do not count all of v2's background idle as BC endpoints.
                terminal = supervised & (
                    ((source == IDLE_CLASS) & (previous == BACKCHANNEL_CLASS))
                    | ((source != IDLE_CLASS) & (torch.tensor(ref) != NONIDLE_CLASS))
                )
                onset = (
                    supervised
                    & (torch.tensor(ref) == NONIDLE_CLASS)
                    & (previous != source)
                )
                intent_onset += torch.bincount(pair[onset], minlength=4).reshape(2, 2)
                intent_confusion += torch.bincount(
                    pair[supervised], minlength=4
                ).reshape(2, 2)
                intent_terminal += torch.bincount(pair[terminal], minlength=4).reshape(
                    2, 2
                )
                teacher = gate.sequence(
                    teacher_logits,
                    out.intent_logits[0, 3::3].float().sigmoid(),
                    args.complete_bias,
                )
            else:
                previous = torch.tensor([-1] + ref[:-1], device=ids.device)
                teacher = model.next_states(
                    teacher_logits,
                    previous,
                    args.complete_bias,
                    args.nonidle_min_complete_prob,
                    finalize_mode=args.finalize_mode,
                ).cpu()
            teacher_confusion += torch.bincount(
                torch.tensor(ref)[valid] * n + teacher[valid], minlength=n * n
            ).reshape(n, n)
            for s, stat in events.items():
                nref, nhyp, offsets = event_offsets(ref, hyp, s, args.event_tolerance)
                stat["reference"] += nref
                stat["predicted"] += nhyp
                stat["offsets"].extend(offsets)
            count += 1
    if not count:
        raise ValueError("No evaluation samples")
    by_state = {}
    for i, name in enumerate(STATES[:n]):
        tp, support, predicted = (
            confusion[i, i].item(),
            confusion[i].sum().item(),
            confusion[:, i].sum().item(),
        )
        by_state[name] = {
            "support": support,
            "precision": tp / max(predicted, 1),
            "recall": tp / support if support else None,
            "f1": 2 * tp / max(support + predicted, 1),
        }
        if i in events:
            event = events[i]
            offsets = event.pop("offsets")
            event.update(
                matched=len(offsets),
                f1=2 * len(offsets) / max(event["reference"] + event["predicted"], 1),
                mean_signed_delay_ms=sum(offsets) * BLOCK_MS / len(offsets)
                if offsets
                else None,
                mean_absolute_delay_ms=sum(abs(v) for v in offsets)
                * BLOCK_MS
                / len(offsets)
                if offsets
                else None,
            )
            by_state[name]["event"] = event
    result = {
        "mode": "closed_loop_continuous_context",
        "finalize_mode": args.finalize_mode,
        "complete_bias": args.complete_bias,
        "nonidle_min_complete_prob": args.nonidle_min_complete_prob,
        "samples": count,
        "truncated_samples": truncated,
        "ignored_blocks": ignored,
        "state_order": STATES[:n],
        "confusion_true_by_predicted": confusion.tolist(),
        "teacher_forced_confusion_true_by_predicted": teacher_confusion.tolist(),
        "teacher_forced_accuracy": teacher_confusion.diag().sum().item()
        / max(teacher_confusion.sum().item(), 1),
        "closed_loop_accuracy": confusion.diag().sum().item()
        / max(confusion.sum().item(), 1),
        ("macro_f1_four_states" if with_intent else "macro_f1_five_states"): sum(
            s["f1"] for s in by_state.values()
        )
        / n,
        "event_tolerance_blocks": args.event_tolerance,
        "by_state": by_state,
    }
    if with_intent:
        result["intent"] = {
            "version": model.config.soulx_intent["version"],
            "accept_threshold": gate.accept,
            "barge_in_threshold": gate.barge,
            "metric_threshold": intent_threshold,
            "supervised_blocks": intent_confusion.sum().item(),
            "closed_loop_true_by_predicted": intent_confusion.tolist(),
            "terminal_true_by_predicted": intent_terminal.tolist(),
            "onset_true_by_predicted": intent_onset.tolist(),
        }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
