"""为测试和模拟配置注入转写事件，不进行真实语音识别。"""

from typing import Iterable

from ...domain.messages import AudioFrame, TranscriptEvent


class ManualTranscriptMock:
    """为模拟测试提供指定文本，不是音频识别引擎。"""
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
