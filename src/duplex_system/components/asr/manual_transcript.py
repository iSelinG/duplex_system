"""Inject transcript events for tests and mock profiles, not for real speech recognition."""

from typing import Iterable

from ...domain.messages import AudioFrame, TranscriptEvent


class ManualTranscriptMock:
    """Supply explicit text for mock tests; not an audio recognition engine."""
    name = "manual_transcript_mock"

    def __init__(self) -> None:
        self.reset()

    def accept_audio(self, frame: AudioFrame) -> Iterable[TranscriptEvent]:
        return ()

    def inject_transcript(self, text: str, audio_end_ms: float) -> TranscriptEvent:
        value = text.strip()
        if not value:
            raise ValueError("transcript_must_not_be_empty")
        self._text = value
        return TranscriptEvent(value, True, self.name, audio_end_ms)

    def current_transcript(self) -> str:
        return self._text

    def reset(self) -> None:
        self._text = ""
