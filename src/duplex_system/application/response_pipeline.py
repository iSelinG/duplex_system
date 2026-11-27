"""Run mock/real LLM and TTS ports in an asynchronous response task with response-ID isolation."""

from threading import Event, RLock, Thread
from typing import Any, Callable, Dict, Optional
from uuid import uuid4

from ..domain.messages import LlmRequest, PlaybackProgress, TtsRequest
from ..domain.states import LlmState, TtsState
from ..ports import LlmPort, TtsPort
from .text_segmenter import TextSegmenter


EventCallback = Callable[[str, str, Dict[str, Any], Optional[str]], None]


class ResponsePipeline:
    """Run LLM and TTS asynchronously while binding every callback to a response ID."""
    def __init__(self, llm: LlmPort, tts: TtsPort, segmenter: TextSegmenter, emit: EventCallback) -> None:
        self.llm = llm
        self.tts = tts
        self.segmenter = segmenter
        self.emit = emit
        self._lock = RLock()
        self._thread: Optional[Thread] = None
        self.llm_cancel = Event()
        self.tts_cancel = Event()
        self.llm_state = LlmState.IDLE
        self.tts_state = TtsState.IDLE
        self.response_id = ""
        self.last_text = ""

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _available(self) -> bool:
        return not self.active

    def start_llm(self, session_id: str, turn_id: str, prompt: str, chain_to_tts: bool = True, assistant_history=()) -> bool:
        with self._lock:
            if not self._available():
                return False
            self.response_id = uuid4().hex
            response_id = self.response_id
            self.last_text = ""
            self.llm_cancel = Event()
            self.tts_cancel = Event()
            self._thread = Thread(
                target=self._run_llm,
                args=(session_id, turn_id, response_id, prompt, chain_to_tts, tuple(assistant_history)),
                daemon=True,
                name=f"response-{self.response_id[:8]}",
            )
            self._thread.start()
            return True

    def start_tts(self, session_id: str, turn_id: str, text: str) -> bool:
        with self._lock:
            if not self._available():
                return False
            self.response_id = uuid4().hex
            response_id = self.response_id
            self.tts_cancel = Event()
            self._thread = Thread(
                target=self._run_tts_text,
                args=(session_id, turn_id, response_id, text),
                daemon=True,
                name=f"tts-{self.response_id[:8]}",
            )
            self._thread.start()
            return True

    def _emit_llm(self, event, response_id: str) -> None:
        if response_id != self.response_id:
            return
        self.llm_state = event.state
        self.emit("llm", "llm.state_changed", {"state": event.state.value, "error": event.error}, response_id)
        if event.state is LlmState.STREAMING:
            self.last_text = event.text
            self.emit("llm", "llm.text_delta", {"delta": event.delta, "text": event.text}, response_id)

    def _run_llm(self, session_id: str, turn_id: str, response_id: str, prompt: str, chain_to_tts: bool, assistant_history) -> None:
        request = LlmRequest(session_id, turn_id, response_id, prompt, assistant_history)
        self.emit("llm", "llm.requested", {"prompt": prompt, "chain_to_tts": chain_to_tts, "assistant_history": list(assistant_history)}, response_id)
        for event in self.llm.stream(request, self.llm_cancel):
            if response_id != self.response_id:
                return
            self._emit_llm(event, response_id)
            if event.state in (LlmState.CANCELLED, LlmState.FAILED):
                return
            if event.state is LlmState.COMPLETED:
                self.last_text = event.text or self.last_text
        if chain_to_tts and self.last_text and not self.llm_cancel.is_set() and not self.tts_cancel.is_set():
            self._run_tts_text(session_id, turn_id, response_id, self.last_text)
        elif not chain_to_tts:
            self.emit("response_pipeline", "response.text_completed", {}, response_id)

    def _run_tts_text(self, session_id: str, turn_id: str, response_id: str, text: str) -> None:
        if response_id != self.response_id:
            return
        segments = self.segmenter.split(text, response_id)
        self.emit("text_segmenter", "text.segmented", {"count": len(segments), "segments": [item.text for item in segments]}, response_id)
        for segment in segments:
            if response_id != self.response_id:
                return
            if self.tts_cancel.is_set():
                self.tts_state = TtsState.CANCELLED
                self.emit("tts", "tts.state_changed", {"state": TtsState.CANCELLED.value}, response_id)
                return
            request = TtsRequest(session_id, turn_id, response_id, segment.segment_id, segment.text)
            self.emit(
                "tts", "tts.segment_requested",
                {"segment_id": segment.segment_id, "sequence": segment.sequence, "text": segment.text, "is_final": segment.is_final},
                response_id,
            )
            for event in self.tts.stream(request, self.tts_cancel):
                if response_id != self.response_id:
                    return
                self.tts_state = event.state
                self.emit("tts", "tts.state_changed", {"state": event.state.value, "error": event.error}, response_id)
                if event.chunk is not None:
                    chunk = event.chunk
                    self.emit(
                        "tts",
                        "tts.audio_chunk",
                        {
                            "response_id": chunk.response_id,
                            "segment_id": chunk.segment_id,
                            "sequence": chunk.sequence,
                            "sample_rate": chunk.sample_rate,
                            "channels": chunk.channels,
                            "sample_format": chunk.sample_format,
                            "duration_ms": chunk.duration_ms,
                            "pcm_bytes": chunk.payload,
                        },
                        response_id,
                    )
                if event.state in (TtsState.CANCELLED, TtsState.FAILED):
                    return
        self.emit("response_pipeline", "response.audio_completed", {"segment_count": len(segments)}, response_id)

    def cancel_llm(self) -> None:
        self.llm_cancel.set()

    def cancel_tts(self) -> None:
        self.tts_cancel.set()

    def report_playback_progress(self, progress: PlaybackProgress) -> bool:
        """Forward confirmed player progress to the LLM implementation for context/history handling."""
        with self._lock:
            if progress.response_id != self.response_id:
                return False
            receiver = getattr(self.llm, "report_playback_progress", None)
            if receiver is None:
                return False
        receiver(progress)
        return True

    def fail_next_llm(self) -> None:
        self.llm.fail_next()

    def fail_next_tts(self) -> None:
        self.tts.fail_next()

    def reset(self) -> None:
        self.cancel_llm()
        self.cancel_tts()
        self.llm_state = LlmState.IDLE
        self.tts_state = TtsState.IDLE
        self.response_id = ""
        self.last_text = ""
