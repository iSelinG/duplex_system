"""Provide the explicit no-ASR option for state-only sessions."""

from typing import Iterable

from ...domain.messages import AudioFrame, TranscriptEvent


class NoTranscript:
    """Explicit no-ASR implementation for state-only runs."""

    name = "no_transcript"

    def accept_audio(self, frame: AudioFrame) -> Iterable[TranscriptEvent]:
        return ()

    def current_transcript(self) -> str:
        return ""

    def reset(self) -> None:
        return None

    def inject_transcript(self, text: str, audio_end_ms: float) -> TranscriptEvent:
        raise ValueError("transcript_source_disabled")
