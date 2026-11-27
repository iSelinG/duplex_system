"""Generate deterministic PCM chunks for playback and cancellation tests."""

import math
from array import array
from threading import Event, Lock
from typing import Iterable

from ...domain.messages import PcmChunk, TtsEvent, TtsRequest
from ...domain.states import TtsState


class StreamingTtsMock:
    """Synthesize deterministic test-tone PCM chunks with cancel/fail controls."""
    name = "pcm_stream_mock"

    def __init__(
        self,
        sample_rate: int,
        first_chunk_ms: int,
        chunk_duration_ms: int,
        audio_duration_ms: int,
        tone_hz: float,
    ) -> None:
        self.sample_rate = sample_rate
        self.first_chunk_ms = first_chunk_ms
        self.chunk_duration_ms = chunk_duration_ms
        self.audio_duration_ms = audio_duration_ms
        self.tone_hz = tone_hz
        self._failure_lock = Lock()
        self._fail_next = False

    def fail_next(self) -> None:
        with self._failure_lock:
            self._fail_next = True

    def _take_failure(self) -> bool:
        with self._failure_lock:
            value = self._fail_next
            self._fail_next = False
            return value

    @staticmethod
    def _wait(cancel: Event, milliseconds: int) -> bool:
        return cancel.wait(max(0, milliseconds) / 1000.0)

    def _pcm(self, start_sample: int, sample_count: int) -> bytes:
        fade = max(1, int(self.sample_rate * 0.01))
        values = array("h")
        for offset in range(sample_count):
            absolute = start_sample + offset
            gain = min(1.0, offset / fade, (sample_count - offset) / fade)
            value = int(0.16 * gain * 32767 * math.sin(2 * math.pi * self.tone_hz * absolute / self.sample_rate))
            values.append(value)
        return values.tobytes()

    def stream(self, request: TtsRequest, cancel: Event) -> Iterable[TtsEvent]:
        yield TtsEvent(TtsState.QUEUED)
        yield TtsEvent(TtsState.SYNTHESIZING)
        if self._wait(cancel, self.first_chunk_ms):
            yield TtsEvent(TtsState.CANCELLED)
            return
        if self._take_failure():
            yield TtsEvent(TtsState.FAILED, error="mock_tts_failure")
            return

        samples_per_chunk = int(self.sample_rate * self.chunk_duration_ms / 1000)
        total_samples = int(self.sample_rate * self.audio_duration_ms / 1000)
        sequence = 0
        for start in range(0, total_samples, samples_per_chunk):
            if cancel.is_set():
                yield TtsEvent(TtsState.CANCELLED)
                return
            sequence += 1
            count = min(samples_per_chunk, total_samples - start)
            chunk = PcmChunk(
                response_id=request.response_id,
                segment_id=request.segment_id,
                sequence=sequence,
                sample_rate=self.sample_rate,
                channels=1,
                sample_format="pcm_s16le",
                payload=self._pcm(start, count),
                duration_ms=round(count * 1000 / self.sample_rate),
            )
            yield TtsEvent(TtsState.STREAMING, chunk=chunk)
            if self._wait(cancel, self.chunk_duration_ms):
                yield TtsEvent(TtsState.CANCELLED)
                return
        yield TtsEvent(TtsState.COMPLETED)
