"""Run the downloaded SoulX state model on CPU, preserving native turn state."""

from pathlib import Path
from threading import RLock
from time import perf_counter
import sys

import numpy as np

from ...domain.messages import StateStep
from ...domain.states import SemanticState


_STATE = {
    "<|user_idle|>": SemanticState.IDLE,
    "<|user_nonidle|>": SemanticState.NONIDLE,
    "<|user_incomplete|>": SemanticState.INCOMPLETE,
    "<|user_complete|>": SemanticState.COMPLETE,
    "<|user_backchannel|>": SemanticState.BACKCHANNEL,
}


class SoulXModelHost:
    """Load one expensive SoulX model and serialize access to its mutable runtime."""
    def __init__(self, project_root: Path, model_config: str) -> None:
        source = project_root.parent / "code" / "SoulX-Duplug" / "SoulX-Duplug-main"
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        from service.model import TurnModel

        self.model = TurnModel(str(project_root / model_config))
        self.lock = RLock()


class SoulXSemanticTurn:
    """Keep per-session SoulX caches and expose native state as StateStep.

    The shared host is restored from this instance's runtime snapshot before
    each frame, preventing one conversation's KV/audio buffers from entering
    another conversation.
    """
    name = "soulx_local"
    model_version = "SoulX-Duplug-0.6B-Bilingual"

    def __init__(self, host: SoulXModelHost, inference_options=None) -> None:
        self.host = host
        self.inference_options = dict(inference_options or {})
        self.runtime = None
        self.latest_text = ""
        self.round_origin_ms = 0.0
        self.model_step_index = 0

    def accept_audio(self, frame):
        with self.host.lock:
            self.host.model.set_runtime_options(self.inference_options)
            self.host.model.restore_runtime(self.runtime)
            start = perf_counter()
            result = self.host.model.process(np.asarray(frame.samples, dtype=np.float32))
            elapsed = (perf_counter() - start) * 1000
            self.runtime = self.host.model.snapshot_runtime()
            native = self.host.model.last_native_state
            if result.get("state") == "speak" and result.get("text"):
                self.latest_text = result["text"]
            if not native:
                return ()
            if native not in _STATE:
                raise ValueError(f"SoulX produced unknown state: {native}")
            input_config = self.host.model.config.infer_config.input
            chunk_samples = int(input_config.chunk_size)
            ahead_ms = float(input_config.audio_ahead_size) * 1000.0 / frame.sample_rate
            chunk_ms = chunk_samples * 1000.0 / frame.sample_rate
            start_ms = self.round_origin_ms - ahead_ms + self.model_step_index * chunk_ms
            end_ms = start_ms + chunk_ms
            raw = self.host.model.last_raw_state or native
            scores = {
                key.removeprefix("user_"): float(value)
                for key, value in self.host.model.last_state_scores.items()
            }
            prediction = StateStep(
                raw_state=raw,
                state=_STATE[native],
                probabilities=scores,
                model_time_ms=elapsed,
                audio_end_ms=min(frame.end_ms, max(0.0, end_ms)),
                model_name=self.name,
                model_version=self.model_version,
                score_scope="five_state_candidates" if scores else "unavailable",
                native_details={"native_state": native, "service_state": result.get("state")},
                audio_start_ms=max(0.0, start_ms),
                observed_at_ms=frame.end_ms,
            )
            if self.runtime.get("past_state") is None:
                self.round_origin_ms = frame.end_ms
                self.model_step_index = 0
            else:
                self.model_step_index += 1
            return (prediction,)

    def reset(self):
        self.runtime = None
        self.latest_text = ""
        self.round_origin_ms = 0.0
        self.model_step_index = 0

    def update_inference(self, settings):
        allowed = {
            "enable_far_field_filter", "enable_boundary_rejudge",
            "enable_incomplete_wait", "enable_idle_history_reset",
        }
        if set(settings) - allowed or any(not isinstance(v, bool) for v in settings.values()):
            raise ValueError("invalid_soulx_inference_settings")
        self.inference_options.update(settings)

    def inject(self, *args, **kwargs):
        raise ValueError("SoulX uses audio inference; manual state injection is disabled")
