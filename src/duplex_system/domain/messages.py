"""Define cross-module audio, model, transcript, command, answer, and event records."""

from dataclasses import asdict, dataclass, field
from time import time
from typing import Any, Dict, Optional, Tuple
from uuid import uuid4

from .states import AcousticVadState, CommandType, LlmState, SemanticState, TtsState, TurnPhase


@dataclass(frozen=True)
class AudioPacket:
    """Transport-level audio bytes with session identity and capture metadata."""
    session_id: str
    sequence: int
    capture_time_ms: int
    sample_rate: int
    channels: int
    sample_format: str
    payload: bytes


@dataclass(frozen=True)
class AudioFrame:
    """Normalized mono samples with a stable start sample and sequence."""
    session_id: str
    sequence: int
    start_sample: int
    sample_rate: int
    samples: Tuple[float, ...]
    is_gap_filled: bool = False

    @property
    def start_ms(self) -> float:
        return self.start_sample * 1000.0 / self.sample_rate

    @property
    def end_ms(self) -> float:
        return (self.start_sample + len(self.samples)) * 1000.0 / self.sample_rate


@dataclass(frozen=True)
class AcousticVadEvent:
    """Energy-based speech/silence observation; not a turn decision."""
    state: AcousticVadState
    confidence: float
    audio_end_ms: float
    rms: float


@dataclass(frozen=True)
class StateStep:
    """One model prediction aligned to source audio, before dialogue decisions.

    ``raw_state`` preserves the native token; ``state`` is the five-state value
    after model-native correction. ``native_details`` carries SoulX's service
    result (idle/nonidle/speak), which is distinct from the five-state token.
    The session consumes this record but does not rewrite model logits or KV.
    """
    raw_state: str
    state: SemanticState
    probabilities: Dict[str, float]
    model_time_ms: float
    audio_end_ms: float
    model_name: str
    model_version: str
    score_scope: str = "unavailable"
    native_details: Optional[Dict[str, Any]] = None
    audio_start_ms: Optional[float] = None
    observed_at_ms: Optional[float] = None


@dataclass(frozen=True)
class TranscriptEvent:
    """Optional final/partial transcription of the user's speech.

    A final nonempty event may become the answer LLM prompt. A semantic VAD
    model such as Streaming can still run without any transcript event.
    """
    text: str
    is_final: bool
    source: str
    audio_end_ms: float


@dataclass(frozen=True)
class Command:
    """One explicit side-effect request such as START_LLM or STOP_PLAYBACK."""
    type: CommandType
    reason: str


@dataclass(frozen=True)
class PolicyDecision:
    """Turn-engine phase, commands, reason, and transition diagnostic."""
    next_phase: TurnPhase
    commands: Tuple[Command, ...]
    policy_name: str
    reason: str
    transition_valid: bool = True
    transition_message: str = ""


@dataclass(frozen=True)
class LlmRequest:
    """Final spoken-user prompt plus session-local committed assistant history."""
    session_id: str
    turn_id: str
    response_id: str
    prompt: str
    assistant_history: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PlaybackProgress:
    """Browser-reported played and queued milliseconds for one response."""
    response_id: str
    played_ms: float
    total_ms: float
    is_final: bool = False


@dataclass(frozen=True)
class LlmEvent:
    """LLM task state and optional incremental/completed answer text."""
    state: LlmState
    delta: str = ""
    text: str = ""
    error: str = ""


@dataclass(frozen=True)
class SpeakableText:
    """Ordered assistant text segment awaiting synthesis."""
    response_id: str
    segment_id: str
    sequence: int
    text: str
    is_final: bool


@dataclass(frozen=True)
class TtsRequest:
    """One assistant text segment to synthesize for the response."""
    session_id: str
    turn_id: str
    response_id: str
    segment_id: str
    text: str


@dataclass(frozen=True)
class PcmChunk:
    """Synthesized audio bytes with response, segment, sequence, and format."""
    response_id: str
    segment_id: str
    sequence: int
    sample_rate: int
    channels: int
    sample_format: str
    payload: bytes
    duration_ms: int


@dataclass(frozen=True)
class TtsEvent:
    """TTS task state and optional PCM chunk."""
    state: TtsState
    chunk: Optional[PcmChunk] = None
    error: str = ""


@dataclass
class RuntimeEvent:
    """Ordered observable event carrying source, payload, audio time, and causation."""
    session_id: str
    sequence: int
    source: str
    event_type: str
    payload: Dict[str, Any] = field(default_factory=dict)
    turn_id: Optional[str] = None
    task_id: Optional[str] = None
    audio_time_ms: Optional[float] = None
    causation_id: Optional[str] = None
    wall_time_ms: int = field(default_factory=lambda: int(time() * 1000))
    event_id: str = field(default_factory=lambda: uuid4().hex)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
