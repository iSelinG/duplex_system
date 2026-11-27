"""Specify the runtime methods required from acoustic, semantic, ASR, LLM, and TTS components."""

from threading import Event
from typing import Iterable, Protocol

from ..domain.messages import (
    AcousticVadEvent, AudioFrame, LlmEvent, LlmRequest, StateStep, SemanticState,
    TtsEvent, TtsRequest, TranscriptEvent, PlaybackProgress,
)


class AcousticVadPort(Protocol):
    """Optional observation input; its events do not replace semantic VAD."""
    name: str
    def accept_audio(self, frame: AudioFrame) -> Iterable[AcousticVadEvent]: ...
    def reset(self) -> None: ...


class SemanticTurnPort(Protocol):
    """Accept audio and return StateStep records from the selected five-state model."""
    name: str
    model_version: str
    def accept_audio(self, frame: AudioFrame) -> Iterable[StateStep]: ...
    def inject(self, state: SemanticState, audio_end_ms: float, confidence: float) -> StateStep: ...
    def reset(self) -> None: ...


class AsrTranscriptPort(Protocol):
    """Optional source of spoken-user transcription for an answer LLM."""
    name: str
    def accept_audio(self, frame: AudioFrame) -> Iterable[TranscriptEvent]: ...
    def inject_transcript(self, text: str, audio_end_ms: float) -> TranscriptEvent: ...
    def current_transcript(self) -> str: ...
    def reset(self) -> None: ...


class LlmPort(Protocol):
    """Stream answer text for a final user transcript and accept playback feedback."""
    name: str
    def stream(self, request: LlmRequest, cancel: Event) -> Iterable[LlmEvent]: ...
    def report_playback_progress(self, progress: PlaybackProgress) -> None: ...
    def fail_next(self) -> None: ...


class TtsPort(Protocol):
    """Stream PCM synthesis events for one answer text segment."""
    name: str
    def stream(self, request: TtsRequest, cancel: Event) -> Iterable[TtsEvent]: ...
    def fail_next(self) -> None: ...
