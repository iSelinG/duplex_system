"""Apply configurable system rules after model/service state is known."""

from dataclasses import asdict, dataclass
from typing import Any, ClassVar, Dict, Optional, Set
from uuid import uuid4

from .messages import Command, PolicyDecision
from .states import CommandType, SemanticState, TurnPhase


@dataclass
class TurnSettings:
    """Configurable system decisions after a model/service state is available.

    For SoulX online service, raw Incomplete never reaches this engine: SoulX
    owns continuation waiting, so the system timeout must remain disabled.
    """
    incomplete_timeout_ms: int = 2000
    incomplete_timeout_enabled: bool = False
    complete_grace_period_ms: int = 0
    allow_complete_without_nonidle: bool = False
    backchannel_interrupts: bool = False
    nonidle_interrupts_response: bool = True
    invalid_transition_action: str = "diagnose"
    history_commit_mode: str = "none"

    MUTABLE: ClassVar[frozenset] = frozenset({
        "incomplete_timeout_ms", "incomplete_timeout_enabled", "complete_grace_period_ms", "allow_complete_without_nonidle",
        "backchannel_interrupts", "nonidle_interrupts_response", "invalid_transition_action", "history_commit_mode",
    })

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def update(self, values: Dict[str, Any]) -> Dict[str, Any]:
        allowed = {
            "incomplete_timeout_ms", "incomplete_timeout_enabled", "complete_grace_period_ms", "allow_complete_without_nonidle",
            "backchannel_interrupts", "nonidle_interrupts_response", "invalid_transition_action", "history_commit_mode",
        }
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unsupported_policy_fields:{','.join(sorted(unknown))}")
        for key, value in values.items():
            if key.endswith("_ms"):
                value = int(value)
                if value < 0 or value > 60000:
                    raise ValueError(f"invalid_policy_value:{key}")
            elif key == "invalid_transition_action":
                if value not in ("diagnose", "reject"):
                    raise ValueError("invalid_policy_value:invalid_transition_action")
            elif key == "history_commit_mode":
                if value not in ("none", "time_ratio"):
                    raise ValueError("invalid_policy_value:history_commit_mode")
            else:
                if not isinstance(value, bool):
                    raise ValueError(f"invalid_policy_value:{key}")
            setattr(self, key, value)
        return self.to_dict()


class TurnEngine:
    """Map accepted turn states and current assistant phase to commands.

    Example: NONIDLE during ASSISTANT_SPEAKING emits separate cancellation
    commands for LLM, TTS, and playback when interruption is enabled.
    This class does not decode five-state logits or run native model waiting.
    """
    LEGAL: Dict[SemanticState, Set[SemanticState]] = {
        SemanticState.IDLE: {SemanticState.IDLE, SemanticState.NONIDLE},
        SemanticState.NONIDLE: {SemanticState.NONIDLE, SemanticState.COMPLETE, SemanticState.INCOMPLETE},
        SemanticState.COMPLETE: {SemanticState.IDLE, SemanticState.NONIDLE},
        SemanticState.INCOMPLETE: {SemanticState.IDLE, SemanticState.NONIDLE},
        SemanticState.BACKCHANNEL: {SemanticState.IDLE, SemanticState.NONIDLE},
    }

    def __init__(self, settings: TurnSettings, response_enabled: bool = True) -> None:
        self.settings = settings
        self.response_enabled = response_enabled
        self.reset()

    def reset(self) -> None:
        self.turn_id = uuid4().hex
        self.phase = TurnPhase.LISTENING
        self.semantic_state = SemanticState.IDLE
        self.speech_seen = False
        self.incomplete_deadline: Optional[float] = None
        self.commit_deadline: Optional[float] = None

    @property
    def assistant_active(self) -> bool:
        return self.phase in (TurnPhase.RESPONSE_COMMITTED, TurnPhase.ASSISTANT_GENERATING, TurnPhase.ASSISTANT_SPEAKING)

    @staticmethod
    def _interrupt(reason: str):
        return (
            Command(CommandType.CANCEL_LLM, reason),
            Command(CommandType.CANCEL_TTS, reason),
            Command(CommandType.STOP_PLAYBACK, reason),
        )

    def _commit(self, reason: str):
        commands = [Command(CommandType.COMMIT_USER_TURN, reason)]
        if self.response_enabled:
            commands.append(Command(CommandType.START_LLM, reason))
        return tuple(commands)

    def handle_semantic(self, state: SemanticState, now: float) -> PolicyDecision:
        """Apply transition checks first, then the configured action for this state.

        ``diagnose`` records an illegal transition but still evaluates it;
        ``reject`` leaves the previous state and phase unchanged.
        """
        previous = self.semantic_state
        valid = state in self.LEGAL.get(previous, set())
        transition_message = "" if valid else f"invalid_semantic_transition:{previous.value}->{state.value}"
        if not valid and self.settings.invalid_transition_action == "reject":
            return PolicyDecision(self.phase, (), "semantic_transition", "rejected", False, transition_message)
        self.semantic_state = state

        if state is SemanticState.NONIDLE:
            self.speech_seen = True
            self.incomplete_deadline = None
            self.commit_deadline = None
            if self.assistant_active and self.settings.nonidle_interrupts_response:
                self.phase = TurnPhase.INTERRUPTED
                return PolicyDecision(self.phase, self._interrupt("semantic_nonidle_barge_in"), "barge_in", "semantic_nonidle", valid, transition_message)
            self.phase = TurnPhase.USER_SPEAKING
            return PolicyDecision(self.phase, (), "turn_activity", "user_speaking", valid, transition_message)

        if state is SemanticState.INCOMPLETE:
            self.phase = TurnPhase.WAITING_CONTINUATION
            self.incomplete_deadline = (
                now + self.settings.incomplete_timeout_ms / 1000.0
                if self.settings.incomplete_timeout_enabled else None
            )
            self.commit_deadline = None
            return PolicyDecision(
                self.phase,
                (Command(CommandType.WAIT_FOR_CONTINUATION, "semantic_incomplete"),),
                "incomplete_timeout",
                "waiting_for_continuation",
                valid,
                transition_message,
            )

        if state is SemanticState.COMPLETE:
            if self.assistant_active:
                return PolicyDecision(self.phase, (), "duplicate_commit_guard", "response_already_active", valid, transition_message)
            if not (self.speech_seen or self.settings.allow_complete_without_nonidle):
                return PolicyDecision(self.phase, (), "complete_guard", "complete_without_nonidle_ignored", valid, transition_message)
            self.incomplete_deadline = None
            if self.settings.complete_grace_period_ms > 0:
                self.phase = TurnPhase.COMMIT_PENDING
                self.commit_deadline = now + self.settings.complete_grace_period_ms / 1000.0
                return PolicyDecision(self.phase, (), "complete_grace_period", "waiting_for_fast_continuation", valid, transition_message)
            self.phase = TurnPhase.RESPONSE_COMMITTED
            return PolicyDecision(self.phase, self._commit("semantic_complete"), "complete_commit", "semantic_complete", valid, transition_message)

        if state is SemanticState.BACKCHANNEL:
            if self.assistant_active and self.settings.backchannel_interrupts:
                self.phase = TurnPhase.INTERRUPTED
                return PolicyDecision(self.phase, self._interrupt("backchannel_interrupt"), "backchannel", "configured_interrupt", valid, transition_message)
            return PolicyDecision(self.phase, (), "backchannel", "no_interrupt", valid, transition_message)

        return PolicyDecision(self.phase, (), "semantic_idle", "no_action", valid, transition_message)

    def tick(self, now: float) -> Optional[PolicyDecision]:
        if self.phase is TurnPhase.WAITING_CONTINUATION and self.incomplete_deadline is not None and now >= self.incomplete_deadline:
            self.incomplete_deadline = None
            self.phase = TurnPhase.RESPONSE_COMMITTED
            return PolicyDecision(self.phase, self._commit("incomplete_timeout_fallback"), "incomplete_timeout", "deadline_elapsed")
        if self.phase is TurnPhase.COMMIT_PENDING and self.commit_deadline is not None and now >= self.commit_deadline:
            self.commit_deadline = None
            self.phase = TurnPhase.RESPONSE_COMMITTED
            return PolicyDecision(self.phase, self._commit("complete_grace_elapsed"), "complete_grace_period", "deadline_elapsed")
        return None

    def response_started(self) -> None:
        self.phase = TurnPhase.ASSISTANT_GENERATING

    def playback_started(self) -> None:
        self.phase = TurnPhase.ASSISTANT_SPEAKING

    def response_finished(self) -> None:
        self.turn_id = uuid4().hex
        self.phase = TurnPhase.LISTENING
        self.semantic_state = SemanticState.IDLE
        self.speech_seen = False
        self.incomplete_deadline = None
        self.commit_deadline = None
