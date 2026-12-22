"""Recording-level diagnostics for a fixed first-confirmed-event scoring window."""

from collections import Counter

import numpy as np
import torch

from .block_clock import block_event_ms
from .turns import (
    COMPLETE,
    DEFAULT_IDLE_THRESHOLD,
    IDLE,
    NONIDLE,
    next_states,
    transition_logits,
)


def block_decisions(
    rounds, times, audio_pairs, speaking, previous, raw, scores, states
):
    """Expose the actual forward trajectory for comparison with a legacy trace."""
    candidates = scores.argmax(-1, keepdim=True)
    before_bias = raw.float().masked_fill(~torch.isfinite(scores), -torch.inf)
    probs_before = before_bias.softmax(-1).gather(-1, candidates).flatten().tolist()
    probs_after = scores.float().softmax(-1).gather(-1, candidates).flatten().tolist()
    candidates = candidates.flatten().tolist()
    audio_ids = torch.stack(audio_pairs).tolist()
    raw_logits = raw.float().tolist()
    prev_ids, final_ids, flags = previous.tolist(), states.tolist(), speaking.tolist()
    blocks = []
    for round_index, info in enumerate(rounds):
        start = info["first_step"]
        stop = (
            rounds[round_index + 1]["first_step"]
            if round_index + 1 < len(rounds)
            else len(times)
        )
        for i in range(start, stop):
            local = i - start
            blocks.append(
                {
                    "round_index": round_index,
                    "block_index": local,
                    "trajectory_index": i,
                    "event_ms": block_event_ms(local, info["start_ms"]),
                    "available_ms": times[i],
                    "warmup": local < info["warmup_blocks"],
                    "speaking": flags[i],
                    "audio_token_ids": audio_ids[i],
                    "previous_state_id": prev_ids[i],
                    "raw_logits": raw_logits[i],
                    "candidate_id": candidates[i],
                    "candidate_prob_before_bias": probs_before[i],
                    "candidate_prob_after_bias": probs_after[i],
                    "final_state_id": final_ids[i],
                }
            )
    return blocks


def candidate_decisions(
    states,
    raw,
    bias,
    *,
    previous=None,
    indices=None,
    nonidle_min_complete_prob=0.0,
    speaking=False,
    raw_complete_threshold=None,
    finalize_mode="raw",
    idle_threshold=DEFAULT_IDLE_THRESHOLD,
    minimal_fsm=False,
    allowed_next=None,
    force_first_nonidle=False,
):
    """Attach the logits' provenance to the first block of each complete run."""
    if previous is None:
        previous = torch.cat((states.new_full((1,), -1), states[:-1]))
    if indices is None:
        indices = torch.where((states == COMPLETE) & (previous != COMPLETE))[0]
    else:
        indices = torch.as_tensor(indices, dtype=torch.long, device=states.device)
    selected = raw[indices]
    raw_argmax = selected.argmax(-1).tolist()
    scores = transition_logits(
        selected,
        previous[indices],
        bias,
        nonidle_min_complete_prob,
        minimal_fsm,
        allowed_next,
    )
    after_bias = scores.argmax(-1)
    confidence = (
        scores.float().softmax(-1).gather(-1, after_bias[:, None]).flatten().tolist()
    )
    voice = speaking[indices] if torch.is_tensor(speaking) else speaking
    without_bias = next_states(
        selected,
        previous[indices],
        speaking=voice,
        raw_complete_threshold=raw_complete_threshold,
        finalize_mode=finalize_mode,
        idle_threshold=idle_threshold,
        minimal_fsm=minimal_fsm,
        allowed_next=allowed_next,
        force_first_nonidle=force_first_nonidle,
    ).tolist()
    logits = selected.float().tolist()
    probs = selected.float().softmax(-1).tolist()
    details = {}
    for (
        index,
        prev,
        raw_id,
        biased_id,
        candidate_prob,
        unbiased_id,
        raw_logits,
        probabilities,
    ) in zip(
        indices.tolist(),
        previous[indices].tolist(),
        raw_argmax,
        after_bias.tolist(),
        confidence,
        without_bias,
        logits,
        probs,
        strict=True,
    ):
        details[index] = {
            "previous_state_id": prev,
            "raw_argmax": raw_id,
            "biased_argmax": biased_id,
            "allowed_candidate_probability": candidate_prob,
            "feedback_state_id": COMPLETE,
            "zero_bias_state_same_history": unbiased_id,
            "bias_changed_decision": unbiased_id != COMPLETE,
            "used_verdict": finalize_mode == "raw"
            and prev == NONIDLE
            and biased_id == IDLE,
            "raw_logits": raw_logits,
            "raw_probabilities": probabilities,
        }
    return details


def source_boundary(row, observed_until_ms):
    end = row.get("source_audio_end_ms")
    if end is not None and (not np.isfinite(end) or not 0 <= end <= observed_until_ms):
        raise ValueError(f"{row['id']}: invalid source_audio_end_ms")
    return end


def annotate_transitions(transitions, decisions, source_end, last_voiced_ms):
    first_candidate = None
    for item in transitions:
        index = item.get("trajectory_index", item["block_index"])
        if item["kind"] == "candidate":
            if first_candidate is None:
                first_candidate = index
            item["decision"] = decisions.get(index)
        elif item["kind"] == "confirm":
            item["from_first_candidate"] = index == first_candidate
        item["event_after_last_voiced"] = (
            None if last_voiced_ms is None else item["event_ms"] > last_voiced_ms
        )
        item["observed_after_last_voiced"] = (
            None if last_voiced_ms is None else item["at_ms"] > last_voiced_ms
        )
        item["event_after_source_end"] = (
            None if source_end is None else item["event_ms"] > source_end
        )
        item["observed_after_source_end"] = (
            None if source_end is None else item["at_ms"] > source_end
        )


def rates(outcomes):
    counts = Counter(outcomes)
    pos = sum(counts[k] for k in ("on_time", "early", "miss"))
    neg = counts["false_interrupt"] + counts["correct_hold"]
    return {
        key: {
            "count": counts[key],
            "n": n,
            "rate_percent": 100 * counts[key] / n if n else None,
        }
        for key, n in (
            ("on_time", pos),
            ("early", pos),
            ("miss", pos),
            ("false_interrupt", neg),
        )
    }


def latency_stats(values):
    if not values:
        return {"n": 0, "p50_ms": None, "p90_ms": None}
    p50, p90 = np.percentile(values, (50, 90))
    return {"n": len(values), "p50_ms": float(p50), "p90_ms": float(p90)}


def summarize_recordings(records, primary):
    clocks = records[0]["scores"].keys()
    by_clock = {}
    for clock in clocks:
        scores = [r["scores"][clock] for r in records]
        by_clock[clock] = {
            "metrics": rates(s["outcome"] for s in scores),
            "miss_breakdown": {
                reason: sum(s["miss_reason"] == reason for s in scores)
                for reason in ("late", "no_event")
            },
        }
    negatives = {}
    neg_timing = {}
    for label in ("incomplete", "backchannel"):
        group = [
            r["scores"][primary]["outcome"] for r in records if r["label"] == label
        ]
        negatives[label] = rates(group)["false_interrupt"]
        false_triggers = [
            r["first_confirm"]
            for r in records
            if r["label"] == label and r["first_confirm"] is not None
        ]
        neg_timing[label] = {}
        for field in (
            "from_first_candidate",
            "event_after_last_voiced",
            "observed_after_last_voiced",
            "event_after_source_end",
            "observed_after_source_end",
        ):
            known = [
                event[field] for event in false_triggers if event[field] is not None
            ]
            neg_timing[label][field] = {
                "count": sum(known),
                "known": len(known),
                "unknown": len(false_triggers) - len(known),
            }
    by_source = {}
    for source in sorted({r["source_subgroup"] for r in records}):
        group = [
            r["scores"][primary]["outcome"]
            for r in records
            if r["source_subgroup"] == source
        ]
        by_source[source] = rates(group)
    first_confirm_routes = {}
    for r in records:
        if r["first_confirm"] is None:
            continue
        decision = r["first_decision"]
        if decision is None:
            route = "unknown"
        elif decision["used_verdict"]:
            route = "nonidle_to_idle_verdict"
        elif (
            decision["raw_argmax"] == NONIDLE and decision["biased_argmax"] == COMPLETE
        ):
            route = "bias_promoted_nonidle"
        elif decision["raw_argmax"] == COMPLETE:
            route = "raw_complete"
        else:
            route = "other"
        first_confirm_routes.setdefault(r["label"], Counter())[route] += 1
    positive = [r["scores"] for r in records if r["label"] in ("complete", "wait")]
    confirmed = [
        s["confirmed"]["delta_ms"]
        for s in positive
        if s["confirmed"]["delta_ms"] is not None
    ]
    on_time_candidates = [
        s["confirmed"]["delta_ms"]
        for s in positive
        if s["event"]["outcome"] == "on_time"
    ]
    return {
        "by_clock": by_clock,
        "neg_by_label": negatives,
        "first_confirm_routes_by_label": first_confirm_routes,
        "neg_first_confirm_timing": neg_timing,
        "by_source_subgroup": by_source,
        "confirmation_latency": {
            "positive_recordings": len(positive),
            "without_confirmation": len(positive) - len(confirmed),
            "all_triggered_pos": latency_stats(confirmed),
            "candidate_on_time_pos": latency_stats(on_time_candidates),
        },
        "eof_pending_recordings": sum(r["eof_drop"] for r in records),
        "eof_pending_without_confirmation_pos": sum(
            r["eof_drop"] and r["scores"]["event"]["miss_reason"] == "no_event"
            for r in records
        ),
    }


def neg_changes(rows, baseline, current):
    changed = {
        label: {"rescued_ids": [], "new_false_interrupt_ids": []}
        for label in ("incomplete", "backchannel")
    }
    for row in rows:
        label, sid = row["label"], row["id"]
        if label in changed and baseline[sid] != current[sid]:
            key = (
                "rescued_ids"
                if baseline[sid] == "false_interrupt"
                else "new_false_interrupt_ids"
            )
            changed[label][key].append(sid)
    return changed
