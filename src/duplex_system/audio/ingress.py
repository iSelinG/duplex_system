"""Validate PCM packet order and accumulate fixed-size audio frames."""

from array import array
from typing import List

from ..domain.messages import AudioFrame
from .timeline import AudioTimeline


class AudioIngress:
    """Convert ordered PCM16 bytes into normalized fixed-size AudioFrame records."""
    def __init__(self, session_id: str, sample_rate: int, frame_samples: int) -> None:
        self.session_id = session_id
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.timeline = AudioTimeline(sample_rate)
        self._residual = array("h")
        self._frame_sequence = 0

    def accept_pcm_s16le(self, payload: bytes) -> List[AudioFrame]:
        if len(payload) % 2:
            raise ValueError("pcm_s16le payload must contain an even number of bytes")
        incoming = array("h")
        incoming.frombytes(payload)
        if incoming.itemsize != 2:
            raise RuntimeError("unexpected int16 item size")
        self._residual.extend(incoming)
        frames: List[AudioFrame] = []
        while len(self._residual) >= self.frame_samples:
            raw = self._residual[: self.frame_samples]
            del self._residual[: self.frame_samples]
            self._frame_sequence += 1
            start = self.timeline.advance(self.frame_samples)
            samples = tuple(max(-1.0, min(1.0, value / 32768.0)) for value in raw)
            frames.append(
                AudioFrame(
                    session_id=self.session_id,
                    sequence=self._frame_sequence,
                    start_sample=start,
                    sample_rate=self.sample_rate,
                    samples=samples,
                )
            )
        return frames

    def reset(self) -> None:
        self._residual = array("h")
        self._frame_sequence = 0
        self.timeline.reset()

    @property
    def pending_samples(self) -> int:
        return len(self._residual)

    def finish(self) -> List[AudioFrame]:
        if not self._residual:
            return []
        raw = self._residual[:]
        self._residual = array("h")
        self._frame_sequence += 1
        start = self.timeline.advance(len(raw))
        return [AudioFrame(
            session_id=self.session_id,
            sequence=self._frame_sequence,
            start_sample=start,
            sample_rate=self.sample_rate,
            samples=tuple(max(-1.0, min(1.0, value / 32768.0)) for value in raw),
        )]
