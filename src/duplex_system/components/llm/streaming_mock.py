"""Emit deterministic LLM text events and cancellation/failure behavior for system tests."""

from threading import Event, Lock
from typing import Iterable

from ...domain.messages import LlmEvent, LlmRequest, PlaybackProgress
from ...domain.states import LlmState


class StreamingLlmMock:
    """Emit reproducible text deltas and cancellation/failure states; no real language model."""
    name = "streaming_text_mock"

    def __init__(self, queued_ms: int, first_token_ms: int, chunk_ms: int, response_template: str) -> None:
        self.queued_ms = queued_ms
        self.first_token_ms = first_token_ms
        self.chunk_ms = chunk_ms
        self.response_template = response_template
        self._failure_lock = Lock()
        self._fail_next = False
        self.playback_progress = None

    def fail_next(self) -> None:
        with self._failure_lock:
            self._fail_next = True

    def report_playback_progress(self, progress: PlaybackProgress) -> None:
        self.playback_progress = progress

    def _take_failure(self) -> bool:
        with self._failure_lock:
            value = self._fail_next
            self._fail_next = False
            return value

    @staticmethod
    def _wait(cancel: Event, milliseconds: int) -> bool:
        return cancel.wait(max(0, milliseconds) / 1000.0)

    def stream(self, request: LlmRequest, cancel: Event) -> Iterable[LlmEvent]:
        yield LlmEvent(LlmState.QUEUED)
        if self._wait(cancel, self.queued_ms):
            yield LlmEvent(LlmState.CANCELLED)
            return
        yield LlmEvent(LlmState.GENERATING)
        if self._wait(cancel, self.first_token_ms):
            yield LlmEvent(LlmState.CANCELLED)
            return
        if self._take_failure():
            yield LlmEvent(LlmState.FAILED, error="mock_llm_failure")
            return

        response_text = self.response_template.replace("{prompt}", request.prompt or "（未提供转写）")
        chunks = [response_text[index : index + 6] for index in range(0, len(response_text), 6)]
        full = ""
        for chunk in chunks:
            if cancel.is_set():
                yield LlmEvent(LlmState.CANCELLED, text=full)
                return
            full += chunk
            yield LlmEvent(LlmState.STREAMING, delta=chunk, text=full)
            if self._wait(cancel, self.chunk_ms):
                yield LlmEvent(LlmState.CANCELLED, text=full)
                return
        yield LlmEvent(LlmState.COMPLETED, text=full)
