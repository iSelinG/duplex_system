"""Define separate semantic, turn, LLM, TTS, playback, and command state enums."""

from enum import Enum


class StringEnum(str, Enum):
    """String-valued enum base used in event and JSON fields."""
    def __str__(self) -> str:
        return self.value


class AcousticVadState(StringEnum):
    """Observed speech or silence, independent of semantic five-state output."""
    SILENCE = "silence"
    SPEECH_START = "speech_start"
    SPEECH = "speech"
    SPEECH_END = "speech_end"


class SemanticState(StringEnum):
    """Five user-turn classes emitted by the semantic state model."""
    IDLE = "idle"
    NONIDLE = "nonidle"
    INCOMPLETE = "incomplete"
    COMPLETE = "complete"
    BACKCHANNEL = "backchannel"


class TurnPhase(StringEnum):
    """System conversation phase after engineering policy, not a model state."""
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    WAITING_CONTINUATION = "waiting_continuation"
    COMMIT_PENDING = "commit_pending"
    RESPONSE_COMMITTED = "response_committed"
    ASSISTANT_GENERATING = "assistant_generating"
    ASSISTANT_SPEAKING = "assistant_speaking"
    INTERRUPTED = "interrupted"


class LlmState(StringEnum):
    """Lifecycle state of the answer text generator."""
    IDLE = "idle"
    QUEUED = "queued"
    GENERATING = "generating"
    STREAMING = "streaming"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class TtsState(StringEnum):
    """Lifecycle state of the speech synthesizer."""
    IDLE = "idle"
    QUEUED = "queued"
    SYNTHESIZING = "synthesizing"
    STREAMING = "streaming"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class PlaybackState(StringEnum):
    """Lifecycle state of the browser/server playback queue."""
    IDLE = "idle"
    BUFFERING = "buffering"
    PLAYING = "playing"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"


class CommandType(StringEnum):
    """Explicit engineering actions issued after a policy decision."""
    NONE = "none"
    WAIT_FOR_CONTINUATION = "wait_for_continuation"
    COMMIT_USER_TURN = "commit_user_turn"
    START_LLM = "start_llm"
    CANCEL_LLM = "cancel_llm"
    CANCEL_TTS = "cancel_tts"
    STOP_PLAYBACK = "stop_playback"
