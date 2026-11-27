"""将模型原生五态与服务信号修正为对外发布的逐块五态。"""

from dataclasses import dataclass
from typing import Dict

from .messages import SemanticVadOutput, StateStep
from .states import SemanticState


@dataclass(frozen=True)
class SemanticPostprocessSettings:
    """五态输出层配置；所有阈值只影响对外状态，不改模型 KV 或 logits。"""

    soulx_service_alignment: bool = True
    legal_transition_mode: str = "off"
    nonidle_confirm_steps: int = 1
    idle_min_probability: float = 0.0
    nonidle_min_probability: float = 0.0
    complete_min_probability: float = 0.0
    incomplete_min_probability: float = 0.0
    backchannel_min_probability: float = 0.0

    @classmethod
    def from_dict(cls, values: Dict) -> "SemanticPostprocessSettings":
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unsupported_semantic_postprocess_fields:{','.join(sorted(unknown))}")
        if "soulx_service_alignment" in values and not isinstance(values["soulx_service_alignment"], bool):
            raise ValueError("invalid_semantic_postprocess_value:soulx_service_alignment")
        if "legal_transition_mode" in values and values["legal_transition_mode"] not in ("off", "hold_previous"):
            raise ValueError("invalid_semantic_postprocess_value:legal_transition_mode")
        if "nonidle_confirm_steps" in values and (isinstance(values["nonidle_confirm_steps"], bool)
                                                   or not isinstance(values["nonidle_confirm_steps"], int)
                                                   or not 1 <= values["nonidle_confirm_steps"] <= 5):
            raise ValueError("invalid_semantic_postprocess_value:nonidle_confirm_steps")
        for key, value in values.items():
            if key in ("soulx_service_alignment", "legal_transition_mode", "nonidle_confirm_steps"):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise ValueError(f"invalid_semantic_postprocess_value:{key}")
        return cls(**values)

    def to_dict(self) -> Dict:
        return {key: getattr(self, key) for key in self.__dataclass_fields__}


class SemanticVadPostprocessor:
    """会话私有的五态输出处理器。

    输入是模型原生 StateStep；输出仍是 StateStep，其中 model_state 保留模型状态，
    state 是可发布的最终五态。服务端点可选择映射为 Complete；置信度策略可独立关闭。
    """

    LEGAL = {
        SemanticState.IDLE: {SemanticState.IDLE, SemanticState.NONIDLE},
        SemanticState.NONIDLE: {SemanticState.NONIDLE, SemanticState.COMPLETE, SemanticState.INCOMPLETE},
        SemanticState.COMPLETE: {SemanticState.IDLE, SemanticState.NONIDLE},
        SemanticState.INCOMPLETE: {SemanticState.IDLE, SemanticState.NONIDLE},
        SemanticState.BACKCHANNEL: {SemanticState.IDLE, SemanticState.NONIDLE},
    }

    def __init__(self, settings: SemanticPostprocessSettings) -> None:
        self.settings = settings
        self.previous_output = SemanticState.IDLE
        self.pending_nonidle = 0

    def process(self, step: StateStep) -> SemanticVadOutput:
        state = step.state
        reasons = []
        details = step.native_details or {}
        service = details.get("service_state") if step.model_name == "soulx_local" else None

        if self.settings.soulx_service_alignment and service:
            # SoulX 的 speak 也可能来自 Incomplete 等待超时，此时原始当前块可能是 Idle。
            if service == "speak" and state is not SemanticState.COMPLETE:
                state = SemanticState.COMPLETE
                reasons.append("soulx_service_endpoint")
            elif service == "idle" and state in (SemanticState.NONIDLE, SemanticState.COMPLETE):
                state = SemanticState.IDLE
                reasons.append("soulx_service_suppressed")

        thresholds = {
            SemanticState.IDLE: self.settings.idle_min_probability,
            SemanticState.NONIDLE: self.settings.nonidle_min_probability,
            SemanticState.COMPLETE: self.settings.complete_min_probability,
            SemanticState.INCOMPLETE: self.settings.incomplete_min_probability,
            SemanticState.BACKCHANNEL: self.settings.backchannel_min_probability,
        }
        threshold = thresholds.get(state, 0.0)
        # SoulX 服务已确认的 speak 端点不能再用本块的 Idle 分数否决。
        service_endpoint = service == "speak" and self.settings.soulx_service_alignment
        if threshold and not service_endpoint:
            if step.score_scope == "five_state_candidates" and state.value in step.probabilities:
                if step.probabilities[state.value] < threshold:
                    state = (SemanticState.NONIDLE if state in (SemanticState.IDLE, SemanticState.COMPLETE, SemanticState.INCOMPLETE)
                             and self.previous_output is SemanticState.NONIDLE else SemanticState.IDLE)
                    reasons.append("confidence_threshold")
            else:
                # 没有可比的五态概率时不猜测；诊断明确说明该阈值没有执行。
                reasons.append("confidence_unavailable")

        if state is SemanticState.NONIDLE and self.previous_output is not SemanticState.NONIDLE:
            self.pending_nonidle += 1
            if self.pending_nonidle < self.settings.nonidle_confirm_steps:
                state = SemanticState.IDLE
                reasons.append("nonidle_confirmation")
        else:
            self.pending_nonidle = 0

        if (self.settings.legal_transition_mode == "hold_previous" and not service_endpoint
                and state not in self.LEGAL[self.previous_output]):
            state = self.previous_output
            reasons.append("illegal_transition_held")

        self.previous_output = state
        return SemanticVadOutput(
            raw_state=step.raw_state, model_state=step.state, state=state,
            probabilities=step.probabilities, score_scope=step.score_scope,
            reasons=tuple(reasons), model_name=step.model_name,
            audio_start_ms=step.audio_start_ms, audio_end_ms=step.audio_end_ms,
            observed_at_ms=step.observed_at_ms,
        )

    def reset(self) -> None:
        self.previous_output = SemanticState.IDLE
        self.pending_nonidle = 0
