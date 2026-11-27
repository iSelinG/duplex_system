"""Maintain source-audio sample positions independently of wall-clock request timing."""

class AudioTimeline:
    """Count source samples so frame timestamps do not depend on request wall time."""
    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.total_samples = 0
        self.gap_samples = 0

    @property
    def audio_time_ms(self) -> float:
        return self.total_samples * 1000.0 / self.sample_rate

    def advance(self, samples: int, gap_filled: bool = False) -> int:
        start = self.total_samples
        self.total_samples += samples
        if gap_filled:
            self.gap_samples += samples
        return start

    def reset(self) -> None:
        self.total_samples = 0
        self.gap_samples = 0
