"""分别定义语义、话轮、LLM、TTS、播放和命令状态枚举。"""

from enum import Enum


class StringEnum(str, Enum):
    """事件与 JSON 字段使用的字符串枚举基类。"""
    def __str__(self) -> str:
        return self.value


class AcousticVadState(StringEnum):
    """声学语音或静音观察，与语义五态输出彼此独立。"""
    SILENCE = "silence"
    SPEECH_START = "speech_start"
    SPEECH = "speech"
    SPEECH_END = "speech_end"


class SemanticState(StringEnum):
    """语义状态模型输出的五种用户话轮状态。"""
    IDLE = "idle"
    NONIDLE = "nonidle"
    INCOMPLETE = "incomplete"
    COMPLETE = "complete"
    BACKCHANNEL = "backchannel"


class TurnPhase(StringEnum):
    """工程策略处理后的系统对话阶段，不属于模型状态。"""
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    WAITING_CONTINUATION = "waiting_continuation"
    COMMIT_PENDING = "commit_pending"
    RESPONSE_COMMITTED = "response_committed"
    ASSISTANT_GENERATING = "assistant_generating"
    ASSISTANT_SPEAKING = "assistant_speaking"
    INTERRUPTED = "interrupted"


class LlmState(StringEnum):
    """回答文本生成器的生命周期状态。"""
    IDLE = "idle"
    QUEUED = "queued"
    GENERATING = "generating"
    STREAMING = "streaming"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class TtsState(StringEnum):
    """语音合成器的生命周期状态。"""
    IDLE = "idle"
    QUEUED = "queued"
    SYNTHESIZING = "synthesizing"
    STREAMING = "streaming"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class PlaybackState(StringEnum):
    """浏览器与服务端播放队列的生命周期状态。"""
    IDLE = "idle"
    BUFFERING = "buffering"
    PLAYING = "playing"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"


class CommandType(StringEnum):
    """策略决策后发出的明确工程动作。"""
    NONE = "none"
    WAIT_FOR_CONTINUATION = "wait_for_continuation"
    COMMIT_USER_TURN = "commit_user_turn"
    START_LLM = "start_llm"
    CANCEL_LLM = "cancel_llm"
    CANCEL_TTS = "cancel_tts"
    STOP_PLAYBACK = "stop_playback"
