"""Recording-relative clocks for 160 ms GLM blocks with 40 ms lookahead."""

BLOCK_MS = 160
LOOKAHEAD_MS = 40


def block_event_ms(index, start_ms=0):
    return start_ms + index * BLOCK_MS + LOOKAHEAD_MS


def block_availability_ms(count, observed_until_ms, start_ms=0):
    """Audio is available after the full block plus lookahead, capped at EOF."""
    return [
        min(block_event_ms(i + 1, start_ms), observed_until_ms) for i in range(count)
    ]
