"""Inject five-state predictions for isolated policy tests without model weights."""

from time import perf_counter
from typing import Iterable

from ...domain.messages import AudioFrame, StateStep
from ...domain.states import SemanticState


class ScriptedSemanticTurnMock:
    """Produce injected five-state steps for policy tests without model inference."""
    name = "scripted_five_state_mock"
    model_version = "mock-v2"

    def __init__(self, default_confidence: float = 0.99) -> None:
        self.default_confidence = default_confidence

    def accept_audio(self, frame: AudioFrame) -> Iterable[StateStep]:
        return ()

    def inject(self, state: SemanticState, audio_end_ms: float, confidence: float = 0.99) -> StateStep:
        started = perf_counter()
        confidence = max(0.0, min(1.0, confidence if confidence is not None else self.default_confidence))
        remainder = (1.0 - confidence) / 4.0
        probabilities = {item.value: remainder for item in SemanticState}
        probabilities[state.value] = confidence
        return StateStep(
            raw_state=state.value,
            state=state,
            probabilities=probabilities,
            model_time_ms=(perf_counter() - started) * 1000.0,
            audio_end_ms=audio_end_ms,
            model_name=self.name,
            model_version=self.model_version,
            score_scope="unavailable",
        )

    def reset(self) -> None:
        return None
