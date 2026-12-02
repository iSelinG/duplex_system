"""Compatibility layer for the legacy turn API.

The implementation now lives in ``runtime.policy``:
- score transforms and block decisions: ``policy.core``
- event stream: ``policy.events``
"""

from __future__ import annotations

from .compat import strict_zip

from runtime.policy.core import (
    IDLE,
    NONIDLE,
    COMPLETE,
    INCOMPLETE,
    BACKCHANNEL,
    allowed_state_mask,
    biased_logits,
    next_states,
    transition_logits,
)
from runtime.policy.events import EventStream as StateStream

__all__ = [
    "IDLE",
    "NONIDLE",
    "COMPLETE",
    "INCOMPLETE",
    "BACKCHANNEL",
    "StateStream",
    "allowed_state_mask",
    "biased_logits",
    "next_states",
    "transition_logits",
    "replay",
    "drive_stream",
]


def replay(
    states,
    availability_ms,
    speech_resumed_ms,
    observed_until_ms,
    hold_ms,
    *,
    on_transition=None,
):
    """Offline from block zero. Only inspect onsets and timers as their time arrives."""
    policy = StateStream(hold_ms, on_transition=on_transition)
    policy.start_segment()
    return drive_stream(
        policy,
        states,
        availability_ms,
        speech_resumed_ms,
        observed_until_ms,
        policy.observe,
    )


def drive_stream(
    policy, blocks, availability_ms, speech_resumed_ms, observed_until_ms, observe
):
    """Deliver only evidence available at this time, with onsets before equal-time timers/blocks."""
    events = []
    onsets = iter(speech_resumed_ms)
    onset = next(onsets, None)

    def advance_to(at):
        nonlocal onset
        while onset is not None and onset <= at:
            deadline = policy.deadline_ms
            if deadline is not None and deadline < onset:
                events.extend(policy.advance(deadline))
            events.extend(policy.advance(onset, speech_resumed=True))
            onset = next(onsets, None)
        deadline = policy.deadline_ms
        if deadline is not None and deadline <= at:
            events.extend(policy.advance(deadline))
        events.extend(policy.advance(at))

    for block, available in strict_zip(blocks, availability_ms):
        advance_to(available)
        _, confirmed = observe(block, available)
        events.extend(confirmed)
    advance_to(observed_until_ms)
    if onset is not None:
        raise ValueError("Speech onset after EOF or invalid onset timestamp")
    policy.end_segment(reason="eof")
    return events
