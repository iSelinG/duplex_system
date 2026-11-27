"""Observe speech energy for display; this mock never predicts semantic five-state turns."""

import math
from typing import Iterable

from ...domain.messages import AcousticVadEvent, AudioFrame
from ...domain.states import AcousticVadState


class EnergyAcousticVadMock:
    """Classify frame energy for observation only; never emits semantic turn states."""
    name = "energy_acoustic_mock"

    def __init__(self, threshold: float, speech_end_frames: int) -> None:
        self.threshold = threshold
        self.speech_end_frames = speech_end_frames
        self.reset()

    def reset(self) -> None:
        self._speaking = False
        self._silence_frames = 0

    def accept_audio(self, frame: AudioFrame) -> Iterable[AcousticVadEvent]:
        rms = math.sqrt(sum(value * value for value in frame.samples) / max(len(frame.samples), 1))
        if rms >= self.threshold:
            self._silence_frames = 0
            state = AcousticVadState.SPEECH if self._speaking else AcousticVadState.SPEECH_START
            self._speaking = True
        elif self._speaking:
            self._silence_frames += 1
            if self._silence_frames >= self.speech_end_frames:
                state = AcousticVadState.SPEECH_END
                self._speaking = False
                self._silence_frames = 0
            else:
                state = AcousticVadState.SPEECH
        else:
            state = AcousticVadState.SILENCE
        confidence = min(0.99, max(0.51, abs(rms - self.threshold) / max(self.threshold, 1e-6)))
        return (AcousticVadEvent(state, confidence, frame.end_ms, rms),)
