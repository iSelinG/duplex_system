"""定义跨模块音频、模型、转写、命令、回答和事件数据结构。"""

from dataclasses import asdict, dataclass, field
from time import time
from typing import Any, Dict, Optional, Tuple
from uuid import uuid4

from .states import AcousticVadState, CommandType, LlmState, SemanticState, TtsState, TurnPhase


@dataclass(frozen=True)
class AudioPacket:
    """传输层音频字节，包含会话标识和采集信息。"""
    session_id: str
    sequence: int
    capture_time_ms: int
    sample_rate: int
    channels: int
    sample_format: str
    payload: bytes


@dataclass(frozen=True)
class AudioFrame:
    """标准化单声道样本，具有稳定的起始样本位置和序号。"""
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
    """基于能量的语音或静音观察，不负责话轮决策。"""
    state: AcousticVadState
    confidence: float
    audio_end_ms: float
    rms: float


@dataclass(frozen=True)
class StateStep:
    """对齐原始音频的一步模型预测，发生在对话决策之前。

    ``raw_state`` 保留原始 token；``state`` 是模型原生修正后的五态。
    ``native_details`` 保存 SoulX 服务结果（idle/nonidle/speak），
    它与五态 token 不同。会话消费该记录，但不修改模型 logits 或 KV。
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
class SemanticVadOutput:
    """语义 VAD 的对外结果：每个模型步骤输出一个最终五态。

    model_state 是模型原生后处理后的状态；state 是本服务配置策略后的最终状态。
    raw_state、概率和原因供诊断，外部消费者只需 state 与音频时间。
    """

    raw_state: str
    model_state: SemanticState
    state: SemanticState
    probabilities: Dict[str, float]
    score_scope: str
    reasons: Tuple[str, ...]
    model_name: str
    audio_start_ms: Optional[float]
    audio_end_ms: float
    observed_at_ms: Optional[float]


@dataclass(frozen=True)
class TranscriptEvent:
    """可选的用户语音中间或最终转写。

    非空终稿可作为回答 LLM 的输入；Streaming 等语义 VAD 模型也可以在没有转写的情况下运行。
    """
    text: str
    is_final: bool
    source: str
    audio_end_ms: float


@dataclass(frozen=True)
class Command:
    """一次明确的执行请求，例如 START_LLM 或 STOP_PLAYBACK。"""
    type: CommandType
    reason: str


@dataclass(frozen=True)
class PolicyDecision:
    """话轮引擎输出的阶段、命令、原因和转移诊断。"""
    next_phase: TurnPhase
    commands: Tuple[Command, ...]
    policy_name: str
    reason: str
    transition_valid: bool = True
    transition_message: str = ""


@dataclass(frozen=True)
class LlmRequest:
    """最终用户语音文本和本会话已提交的助手历史。"""
    session_id: str
    turn_id: str
    response_id: str
    prompt: str
    assistant_history: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PlaybackProgress:
    """浏览器回传的单次回答已播与总时长。"""
    response_id: str
    played_ms: float
    total_ms: float
    is_final: bool = False


@dataclass(frozen=True)
class LlmEvent:
    """LLM 任务状态及可选的增量或完整回答文本。"""
    state: LlmState
    delta: str = ""
    text: str = ""
    error: str = ""


@dataclass(frozen=True)
class SpeakableText:
    """等待合成的有序助手文本片段。"""
    response_id: str
    segment_id: str
    sequence: int
    text: str
    is_final: bool


@dataclass(frozen=True)
class TtsRequest:
    """一次回答中待合成的单个助手文本片段。"""
    session_id: str
    turn_id: str
    response_id: str
    segment_id: str
    text: str


@dataclass(frozen=True)
class PcmChunk:
    """带回答、片段、序号和格式信息的合成音频字节。"""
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
    """TTS 任务状态和可选 PCM 块。"""
    state: TtsState
    chunk: Optional[PcmChunk] = None
    error: str = ""


@dataclass
class RuntimeEvent:
    """有序可观察事件，保存来源、载荷、音频时间和因果关联。"""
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
