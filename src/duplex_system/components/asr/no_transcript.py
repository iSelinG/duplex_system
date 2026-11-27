"""为只观察五态的会话提供明确的无 ASR 选项。"""

from typing import Iterable

from ...domain.messages import AudioFrame, TranscriptEvent


class NoTranscript:
    """只运行状态模型时使用的无 ASR 实现。"""

    name = "no_transcript"

    def accept_audio(self, frame: AudioFrame) -> Iterable[TranscriptEvent]:
        return ()

    def current_transcript(self) -> str:
        return ""

    def reset(self) -> None:
        return None

    def inject_transcript(self, text: str, audio_end_ms: float) -> TranscriptEvent:
        raise ValueError("transcript_source_disabled")
