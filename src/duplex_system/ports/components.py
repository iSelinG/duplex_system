"""定义声学、语义、ASR、LLM 与 TTS 组件必须实现的运行接口。"""

from threading import Event
from typing import Iterable, Protocol

from ..domain.messages import (
    AcousticVadEvent, AudioFrame, LlmEvent, LlmRequest, StateStep, SemanticState,
    TtsEvent, TtsRequest, TranscriptEvent, PlaybackProgress,
)


class AcousticVadPort(Protocol):
    """可选声学观察接口；其事件不能替代语义 VAD 输出。"""
    name: str
    def accept_audio(self, frame: AudioFrame) -> Iterable[AcousticVadEvent]: ...
    def reset(self) -> None: ...


class SemanticTurnPort(Protocol):
    """接收音频，并从选定五态模型返回 StateStep 记录。"""
    name: str
    model_version: str
    def accept_audio(self, frame: AudioFrame) -> Iterable[StateStep]: ...
    def inject(self, state: SemanticState, audio_end_ms: float, confidence: float) -> StateStep: ...
    def reset(self) -> None: ...


class AsrTranscriptPort(Protocol):
    """可选的用户语音转写来源，为回答 LLM 提供文本。"""
    name: str
    def accept_audio(self, frame: AudioFrame) -> Iterable[TranscriptEvent]: ...
    def inject_transcript(self, text: str, audio_end_ms: float) -> TranscriptEvent: ...
    def current_transcript(self) -> str: ...
    def reset(self) -> None: ...


class LlmPort(Protocol):
    """根据最终用户转写流式产生回答文本，并接收播放进度回传。"""
    name: str
    def stream(self, request: LlmRequest, cancel: Event) -> Iterable[LlmEvent]: ...
    def report_playback_progress(self, progress: PlaybackProgress) -> None: ...
    def fail_next(self) -> None: ...


class TtsPort(Protocol):
    """为一个回答文本片段流式输出 PCM 合成事件。"""
    name: str
    def stream(self, request: TtsRequest, cancel: Event) -> Iterable[TtsEvent]: ...
    def fail_next(self) -> None: ...
