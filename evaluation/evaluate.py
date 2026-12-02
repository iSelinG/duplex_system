"""Evaluate native-table checkpoints with their predicted states fed back."""

import argparse
import json
from pathlib import Path

import torch

from soulx_swift.data import STATES, encode_sequence, row_sequence
from soulx_swift.model import SoulXQwen3ForStatePrediction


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
    parser.add_argument("--nonidle-min-complete-prob", type=float, default=0.0)
    parser.add_argument("--turn-config", type=Path, help="JSON turn policy")
    parser.add_argument(
        "--preset",
        choices=("v7", "soulx_online", "soulx_official_eval", "streaming_rt"),
    )
    args = parser.parse_args()
    if not 0 <= args.nonidle_min_complete_prob <= 1:
        parser.error("--nonidle-min-complete-prob must be in [0, 1]")
    if args.event_tolerance < 0:
        parser.error("event-tolerance must be nonnegative")
    from runtime.policy.config import load_policy

    policy = load_policy(args.turn_config, args.preset)
    policy["runtime"]["score"]["complete_bias"]["value"] = float(args.complete_bias)
    policy["runtime"]["score"]["conditional_bias_gate"]["enabled"] = bool(
        args.nonidle_min_complete_prob > 0
    )
    policy["runtime"]["score"]["conditional_bias_gate"][
        "min_raw_complete_prob"
    ] = float(args.nonidle_min_complete_prob)
    model = (
        SoulXQwen3ForStatePrediction.from_pretrained(
            args.model, torch_dtype=getattr(torch, args.dtype)
        )
        .to(args.device)
        .eval()
    )
    confusion = torch.zeros(5, 5, dtype=torch.long)
    teacher_confusion = torch.zeros_like(confusion)
    events = {s: {"reference": 0, "predicted": 0, "offsets": []} for s in range(1, 5)}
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
            ids = torch.tensor([encoded["input_ids"]], device=args.device)
            ref = encoded["labels"][4::3]
            hyp = model.closed_loop_decode(
                ids,
                args.complete_bias,
                args.nonidle_min_complete_prob,
                policy=policy,
            )[0][0].tolist()
            valid = torch.tensor(ref) >= 0
            ignored += (~valid).sum().item()
            confusion += torch.bincount(
                torch.tensor(ref)[valid] * 5 + torch.tensor(hyp)[valid], minlength=25
            ).reshape(5, 5)
            teacher_logits = model(ids, use_cache=False).logits[0, 3::3]
            previous = torch.tensor([-1] + ref[:-1], device=ids.device)
            from runtime.policy.core import decide_block

            teacher = decide_block(
                teacher_logits,
                previous,
                policy["runtime"],
                speaking=False,
            ).state.cpu()
            teacher_confusion += torch.bincount(
                torch.tensor(ref)[valid] * 5 + teacher[valid], minlength=25
            ).reshape(5, 5)
            for s, stat in events.items():
                nref, nhyp, offsets = event_offsets(ref, hyp, s, args.event_tolerance)
                stat["reference"] += nref
                stat["predicted"] += nhyp
                stat["offsets"].extend(offsets)
            count += 1
    if not count:
        raise ValueError("No evaluation samples")
    by_state = {}
    for i, name in enumerate(STATES):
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
                mean_signed_delay_ms=sum(offsets) * 160 / len(offsets)
                if offsets
                else None,
                mean_absolute_delay_ms=sum(abs(v) for v in offsets) * 160 / len(offsets)
                if offsets
                else None,
            )
            by_state[name]["event"] = event
    result = {
        "mode": "closed_loop_continuous_context",
        "complete_bias": args.complete_bias,
        "nonidle_min_complete_prob": args.nonidle_min_complete_prob,
        "samples": count,
        "truncated_samples": truncated,
        "ignored_blocks": ignored,
        "state_order": STATES,
        "confusion_true_by_predicted": confusion.tolist(),
        "teacher_forced_confusion_true_by_predicted": teacher_confusion.tolist(),
        "teacher_forced_accuracy": teacher_confusion.diag().sum().item()
        / max(teacher_confusion.sum().item(), 1),
        "closed_loop_accuracy": confusion.diag().sum().item()
        / max(confusion.sum().item(), 1),
        "macro_f1_five_states": sum(s["f1"] for s in by_state.values()) / 5,
        "event_tolerance_blocks": args.event_tolerance,
        "by_state": by_state,
    }
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
