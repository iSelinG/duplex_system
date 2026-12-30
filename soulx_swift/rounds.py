"""Causal scheduling of Silero observations, round-local GLM blocks and hold timers."""

import math
from bisect import bisect_right
from itertools import pairwise

from .block_clock import BLOCK_MS
from .turns import StateStream


def validate_marks(marks, end):
    last = -math.inf
    for mark in marks:
        at, origin = mark["frame_end_ms"], mark["start_ms"]
        if (
            not 0 <= at <= end
            or at <= last
            or type(mark["voiced"]) is not bool
            or type(mark["end"]) is not bool
        ):
            raise ValueError("Invalid or unordered Silero edge")
        if origin is not None and (not mark["voiced"] or not 0 <= origin <= at):
            raise ValueError("Invalid Silero pre-roll origin")
        if mark["end"] and mark["voiced"]:
            raise ValueError("Voiced frame marked as VAD end")
        last = at


def decode_rounds(
    decoder,
    mode,
    hold,
    feedback,
    speaking_source,
    marks,
    end,
    load_blocks,
    *,
    round_end="silero",
    hold_scope=None,
    reset_on_candidate=False,
    cancel_while_voiced=False,
    intent_trace=None,
    barge_in_threshold=None,
    confirmation_mode="1",
    barge_in_trace=None,
):
    """load_blocks(origin_ms) supplies pairs and their recording-absolute input times."""
    validate_marks(marks, end)
    if reset_on_candidate and mode != "silero-rounds":
        raise ValueError("Candidate reset requires silero-rounds")
    rounds, transitions, steps, events = [], [], [], []

    def tagged(item):
        origin = item.get("round_index", len(rounds) - 1)
        return dict(
            item,
            round_index=origin,
            trajectory_index=rounds[origin]["first_step"] + item["block_index"],
        )

    stream = StateStream(
        hold,
        decoder=decoder,
        cancel_feedback=feedback,
        reset_on_confirm=mode == "silero-rounds",
        speaking_source=speaking_source,
        hold_scope=hold_scope,
        reset_on_candidate=reset_on_candidate,
        cancel_while_voiced=cancel_while_voiced,
        barge_in_threshold=barge_in_threshold,
        confirmation_mode=confirmation_mode,
        on_transition=lambda item: transitions.append(tagged(item)),
    )
    blocks, times = [], []
    cursor = 0

    def open_round(origin, detected):
        rounds.append(
            {
                "start_ms": origin,
                "detected_ms": detected,
                "first_step": len(steps),
                "warmup_blocks": 0,
            }
        )
        pairs, availability = load_blocks(origin)
        if (
            len(pairs) != len(availability)
            or any(not math.isfinite(t) or t < origin or t > end for t in availability)
            or any(a > b for a, b in pairwise(availability))
        ):
            raise ValueError("Invalid round block availability")
        return pairs, availability, 0

    if mode == "continuous":
        stream.start_segment()
        blocks, times, cursor = open_round(0, 0)
    edge_times = [m["frame_end_ms"] for m in marks]
    edges = iter(marks)
    mark = next(edges, None)
    while True:
        edge_time = mark["frame_end_ms"] if mark else math.inf
        block_time = (
            max(times[cursor], rounds[-1]["detected_ms"])
            if stream.segment_active and cursor < len(times)
            else math.inf
        )
        deadline = stream.deadline_ms if stream.deadline_ms is not None else math.inf
        at = min(edge_time, block_time, deadline)
        if at > end:
            break
        opened = None
        was_active = stream.segment_active
        if edge_time == at:
            opened, confirmed = stream.accept_vad(
                mark,
                start_on_silero=mode != "continuous",
                end_on_silence=mode == "silero-rounds" and round_end == "silero",
            )
            mark = next(edges, None)
        elif deadline == at:
            confirmed = stream.advance(at)
        else:
            # A block ending before the first voiced frame only warms the decoder.
            warmup = (
                mode != "continuous"
                and stream.start_ms + (cursor + 1) * BLOCK_MS
                <= rounds[-1]["detected_ms"] - 32
            )
            if 3 * (cursor + 1) + 1 > decoder.model.config.max_position_embeddings:
                raise ValueError("Active round exceeds decoder position capacity")
            previous, speaking = decoder.previous, stream.speaking
            if times[cursor] < rounds[-1]["detected_ms"]:
                # Pre-roll was buffered before detection. Its features and VAD flag
                # both use the original block cutoff, even when delivered in a burst.
                k = bisect_right(edge_times, times[cursor]) - 1
                speaking = speaking_source == "vad" and k >= 0 and marks[k]["voiced"]
            state, raw, _, confirmed = stream.push(
                blocks[cursor][None], at, warmup=warmup, speaking=speaking
            )
            steps.append((previous, state, raw, speaking, at, blocks[cursor]))
            if intent_trace is not None:
                # One live observation per trajectory index. KV rollback can
                # also run decoder.push internally without advancing audio.
                intent_trace.append(
                    (stream.last_intent_prob, stream.last_intent_suppressed)
                )
            if barge_in_trace is not None:
                barge_in_trace.append(
                    (stream.last_barge_in_triggered, stream.last_barge_in_active)
                )
            rounds[-1]["warmup_blocks"] += int(warmup)
            cursor += 1
        events.extend(tagged(e) for e in confirmed)
        if was_active and (not stream.segment_active or opened is not None):
            rounds[-1].update(end_ms=at, end_reason=stream.end_reason or "confirmed")
        if opened is not None:
            blocks, times, cursor = open_round(opened, at)
    if stream.segment_active:
        rounds[-1].update(end_ms=end, end_reason="eof")
    if stream.segment_active or stream.posthoc:
        events.extend(tagged(e) for e in stream.advance(end))
        stream.end_segment(reason="eof")
    return steps, events, transitions, rounds
