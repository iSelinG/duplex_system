"""Streaming Semantic VAD WebSocket Server (NPUGraph + Static KV Cache accelerated).

Four-state checkpoints share the native or graph decoder with five-state models.
They allow nonidle -> idle and only confirm a turn after a model complete passes
the optional intent threshold and the existing Silero hold. No timer creates a
complete. Clients can combine barge_in_candidate with playback state.

[Deployment-Only Post-Processing Optimization]
Aligns online causal decoding with soulx_swift.vad_start, soulx_swift.encode_glm,
soulx_swift.model.NativeBlockDecoder, and soulx_swift.turns.StateStream, and layers
production-only post-processing on top of unmodified 5-state argmax inference:
  1. Product-only hold (240 ms) + cancel_while_voiced=True (posthoc, no rollback);
  2. Confidence-adaptive incomplete silence fallback (excluding nonidle prob,
     T_max=2000ms, T_min=440ms [40+160+240], p_ref=0.55, gamma=1.5; pass
     incomplete_timeout_max_ms=0 to disable for pure offline benchmarks);
  3. Server-side automatic KV cache cleanup (post_turn_reset_silence_ms=800ms,
     idle_reset_silence_ms=4000ms) for clients that do not send explicit reset.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import math
import os
import sys
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from transformers import StaticCache, WhisperFeatureExtractor

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

# Ensure workspace repo and third_party WhisperVQ encoder are importable.
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
for extra_path in (WORKSPACE_ROOT / "repo", WORKSPACE_ROOT / "third_party"):
    if extra_path.exists() and str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from soulx_swift.data import STATES  # noqa: E402
from soulx_swift.encode_glm import (  # noqa: E402
    AHEAD,
    BLOCK,
    CODE,
    HISTORY,
    RATE,
    WhisperVQBlocks,
)
from soulx_swift.model import (  # noqa: E402
    NativeBlockDecoder,
    SoulXQwen3ForStatePrediction,
)
from soulx_swift.turns import (  # noqa: E402
    IntentGate,
    StateStream,
    allowed_state_mask,
    check_four_state_options,
    intent_thresholds,
    next_states,
    validate_intent_threshold,
)
from soulx_swift.vad_start import SileroStartGate  # noqa: E402

SILERO_FRAME = 512  # 32 ms at 16 kHz
DOCS_HTML_PATH = WORKSPACE_ROOT / "docs" / "api_docs.html"
DEMO_HTML_PATH = WORKSPACE_ROOT / "docs" / "web_demo.html"
DEFAULT_FSM_TABLE = WORKSPACE_ROOT / "repo" / "config" / "fsm_5class.json"

DEMO_WAV_ALLOWLIST = {
    "complete_real_002.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/complete/real/complete_real_002.wav",
    "complete_real_003.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/complete/real/complete_real_003.wav",
    "complete_real_004.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/complete/real/complete_real_004.wav",
    "incomplete_real_001.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/incomplete/real/incomplete_real_001.wav",
    "incomplete_real_002.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/incomplete/real/incomplete_real_002.wav",
    "incomplete_real_004.wav": WORKSPACE_ROOT
    / "data/Easy-Turn-Testset/testset/incomplete/real/incomplete_real_004.wav",
}


def _percentile(values: list[float], pct: float) -> Optional[float]:
    if not values:
        return None
    arr = sorted(values)
    idx = min(len(arr) - 1, max(0, int(round((len(arr) - 1) * (pct / 100.0)))))
    return round(float(arr[idx]), 2)


def _infer_stats(values: list[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "p50": None, "p90": None, "count": 0}
    return {
        "mean": round(float(sum(values) / len(values)), 2),
        "p50": _percentile(values, 50.0),
        "p90": _percentile(values, 90.0),
        "count": len(values),
    }

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("soulx_vad_ws")


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu:0"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def device_sync(device: str) -> None:
    if device.startswith("npu") and hasattr(torch, "npu"):
        torch.npu.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    return default


def has_intent_head(model) -> bool:
    return getattr(model.config, "soulx_intent", None) is not None


@dataclass
class SessionConfig:
    format: str = "pcm16"  # pcm16 | float32
    segment_mode: str = "silero-rounds"  # silero-rounds | silero-start | continuous
    round_end: str = "explicit"  # silero | explicit
    complete_bias: float = 0.0
    hold_ms: int = 120
    hold_scope: str = "posthoc"  # round | posthoc
    cancel_feedback: Optional[str] = None  # incomplete | nonidle | none | None(auto)
    finalize_mode: str = "argmax"  # argmax | raw | allowed
    speaking_source: str = "vad"  # vad | segment
    raw_complete_threshold: Optional[float] = None
    idle_threshold: float = 0.75
    nonidle_min_complete_prob: float = 0.0
    minimal_fsm: bool = False
    force_first_nonidle: bool = False
    cancel_while_voiced: bool = True
    reset_on_candidate: bool = False
    vad_threshold: float = 0.5
    min_silence_ms: int = 500
    pre_roll_ms: int = 500
    incomplete_timeout_max_ms: int = 1500  # 0 = disabled; score=0 waits max_ms
    incomplete_timeout_min_ms: int = 440   # 40ms ahead + 160ms block + 240ms hold
    incomplete_timeout_pref: float = 0.55
    incomplete_timeout_gamma: float = 1.5
    incomplete_timeout_exclude_nonidle: bool = True
    max_silent_nonidle_chunks: int = 1     # >=0: max consecutive wholly-silent chunks allowed to stay nonidle (-1 = disabled)
    silent_complete_min_prob: float = 0.05 # min raw p_complete required to pick complete over incomplete when nonidle is suppressed
    post_turn_reset_silence_ms: int = 800  # 0 = disabled; reset KV after turn_complete silence
    idle_reset_silence_ms: int = 4000      # 0 = disabled; reset KV after long idle/backchannel silence
    emit_vad: bool = False
    emit_transitions: bool = True
    accept_intent_threshold: float | None = None
    barge_in_threshold: float | None = None

    def __post_init__(self) -> None:
        self.accept_intent_threshold = validate_intent_threshold(self.accept_intent_threshold)
        self.barge_in_threshold = validate_intent_threshold(self.barge_in_threshold)
        if self.format not in ("pcm16", "float32"):
            raise ValueError(f"Unsupported format: {self.format}")
        if self.segment_mode not in ("silero-rounds", "silero-start", "continuous"):
            raise ValueError(f"Unsupported segment_mode: {self.segment_mode}")
        if self.round_end not in ("silero", "explicit"):
            raise ValueError(f"Unsupported round_end: {self.round_end}")
        if self.finalize_mode not in ("argmax", "raw", "allowed"):
            raise ValueError(f"Unsupported finalize_mode: {self.finalize_mode}")
        if self.incomplete_timeout_max_ms < 0:
            raise ValueError("incomplete_timeout_max_ms must be >= 0")
        if self.incomplete_timeout_min_ms < 0:
            raise ValueError("incomplete_timeout_min_ms must be >= 0")
        if self.incomplete_timeout_pref <= 0:
            raise ValueError("incomplete_timeout_pref must be > 0")
        if self.incomplete_timeout_gamma <= 0:
            raise ValueError("incomplete_timeout_gamma must be > 0")
        if self.max_silent_nonidle_chunks < -1:
            raise ValueError("max_silent_nonidle_chunks must be >= -1")
        if not math.isfinite(self.silent_complete_min_prob) or not 0.0 <= self.silent_complete_min_prob <= 1.0:
            raise ValueError("silent_complete_min_prob must be in [0, 1]")
        if self.post_turn_reset_silence_ms < 0:
            raise ValueError("post_turn_reset_silence_ms must be >= 0")
        if self.idle_reset_silence_ms < 0:
            raise ValueError("idle_reset_silence_ms must be >= 0")
        if self.finalize_mode == "argmax":
            self.complete_bias = 0.0
            self.nonidle_min_complete_prob = 0.0
            self.raw_complete_threshold = None
            self.idle_threshold = 0.75
            self.minimal_fsm = False
            self.force_first_nonidle = False
            self.hold_scope = "posthoc"
            self.cancel_feedback = None
            self.reset_on_candidate = False
        elif self.hold_scope == "posthoc" and self.cancel_feedback not in (None, "none"):
            self.cancel_feedback = "none"

    def for_model(self, model) -> SessionConfig:
        """Validate before allocating a slot or changing a live session's config."""
        if not has_intent_head(model):
            if self.accept_intent_threshold is not None or self.barge_in_threshold is not None:
                raise ValueError("Intent thresholds require a four-state checkpoint with an intent head")
            return self
        if self.finalize_mode != "argmax":
            raise ValueError("Four-state checkpoints require finalize_mode=argmax")
        if self.max_silent_nonidle_chunks != -1 or self.incomplete_timeout_max_ms != 0:
            logger.warning(
                "Four-state mode disables the silent guard and fallback timers "
                "(max_silent_nonidle_chunks=-1, incomplete_timeout_max_ms=0)"
            )
            return replace(self, max_silent_nonidle_chunks=-1, incomplete_timeout_max_ms=0)
        return self

    @classmethod
    def from_mapping(cls, base: "SessionConfig", params: dict[str, Any]) -> "SessionConfig":
        data = asdict(base)
        for key in list(data.keys()):
            if key in ("accept_intent_threshold", "barge_in_threshold") and key in params:
                val = params[key]
                if isinstance(val, bool):
                    raise ValueError(f"{key} must be a number or null")
                data[key] = None if str(val).lower() in ("none", "null", "") else float(val)
                continue
            if key not in params or params[key] is None or params[key] == "":
                continue
            val = params[key]
            if key in (
                "hold_ms",
                "min_silence_ms",
                "pre_roll_ms",
                "incomplete_timeout_max_ms",
                "incomplete_timeout_min_ms",
                "max_silent_nonidle_chunks",
                "post_turn_reset_silence_ms",
                "idle_reset_silence_ms",
            ):
                data[key] = int(val)
            elif key in (
                "complete_bias",
                "idle_threshold",
                "nonidle_min_complete_prob",
                "vad_threshold",
                "incomplete_timeout_pref",
                "incomplete_timeout_gamma",
                "silent_complete_min_prob",
            ):
                data[key] = float(val)
            elif key == "raw_complete_threshold":
                data[key] = None if str(val).lower() in ("none", "null") else float(val)
            elif key in (
                "minimal_fsm",
                "force_first_nonidle",
                "cancel_while_voiced",
                "reset_on_candidate",
                "incomplete_timeout_exclude_nonidle",
                "emit_vad",
                "emit_transitions",
            ):
                data[key] = parse_bool(val, data[key])
            elif key == "cancel_feedback":
                s = str(val).strip().lower()
                data[key] = None if s in ("", "auto", "null", "none") else s
            else:
                data[key] = str(val).strip()

        return cls(**data)


class NPUGraphWhisperEncoder:
    """Stateless NPUGraph wrapper around WhisperVQEncoder for fixed 1.16s windows (FP32)."""

    def __init__(self, whisper_blocks: WhisperVQBlocks, device: str):
        self.whisper_blocks = whisper_blocks
        self.extractor = whisper_blocks.extractor
        self.encoder = whisper_blocks.encoder
        self.device = device
        self.first_code = HISTORY // CODE
        self.use_graph = False

        dummy = np.zeros(HISTORY + BLOCK + AHEAD, dtype=np.float32)
        b0 = self.extractor(
            [dummy],
            sampling_rate=RATE,
            return_attention_mask=True,
            return_tensors="pt",
            padding="longest",
            pad_to_multiple_of=CODE,
        )
        self.feat_shape = tuple(b0["input_features"].shape)
        self.mask_shape = tuple(b0["attention_mask"].shape)

        if device.startswith("npu") and hasattr(torch, "npu") and hasattr(torch.npu, "NPUGraph"):
            torch.npu.set_device(device)
            self.static_feat = b0["input_features"].to(
                device=device, dtype=next(self.encoder.parameters()).dtype
            ).clone()
            self.static_mask = b0["attention_mask"].to(device=device).clone()

            with torch.inference_mode():
                for _ in range(3):
                    _ = self.encoder(
                        input_features=self.static_feat,
                        attention_mask=self.static_mask,
                    ).quantized_token_ids
                torch.npu.synchronize()

                self.graph = torch.npu.NPUGraph()
                with torch.npu.graph(self.graph):
                    self.static_codes = self.encoder(
                        input_features=self.static_feat,
                        attention_mask=self.static_mask,
                    ).quantized_token_ids
                torch.npu.synchronize()
            self.use_graph = True
            logger.info(
                "WhisperVQEncoder NPUGraph captured on %s (mel=%s)",
                device,
                self.feat_shape,
            )

    @torch.inference_mode()
    def encode_window(self, window: np.ndarray) -> list[int]:
        if not self.use_graph:
            return self.whisper_blocks([window])[0]
        batch = self.extractor(
            [window],
            sampling_rate=RATE,
            return_attention_mask=True,
            return_tensors="pt",
            padding="longest",
            pad_to_multiple_of=CODE,
        )
        feat = batch["input_features"]
        mask = batch["attention_mask"]
        if tuple(feat.shape) != self.feat_shape or tuple(mask.shape) != self.mask_shape:
            return self.whisper_blocks([window])[0]
        # Synchronous H2D copy avoids async DMA race with NPUGraph.replay() on pageable CPU tensors.
        torch.npu.set_device(self.device)
        self.static_feat.copy_(feat, non_blocking=False)
        self.static_mask.copy_(mask, non_blocking=False)
        self.graph.replay()
        return self.static_codes[0, self.first_code : self.first_code + 2].tolist()


class GraphQwenSlot:
    """Pre-captured StaticCache + NPUGraph execution slot for Qwen3-0.6B (step=4 and step=3)."""

    def __init__(
        self,
        slot_id: int,
        model: SoulXQwen3ForStatePrediction,
        device: str,
        dtype: torch.dtype,
        max_cache_len: int = 1024,
    ):
        self.slot_id = slot_id
        self.model = model
        self.device = device
        self.dtype = dtype
        self.max_cache_len = max_cache_len
        self.min_val = torch.finfo(dtype).min

        torch.npu.set_device(device)
        self.cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        self._col_idx = torch.arange(max_cache_len, device=device, dtype=torch.long).view(1, 1, 1, max_cache_len)
        self._row3 = torch.arange(3, device=device, dtype=torch.long).view(1, 1, 3, 1)
        self._off3 = torch.arange(3, device=device, dtype=torch.long)

        # Static buffers for initial 4-token block (2 header + 2 audio)
        self.ids4 = torch.zeros((1, 4), dtype=torch.long, device=device)
        self.pos4 = torch.arange(4, dtype=torch.long, device=device)
        self.attn4 = torch.full((1, 1, 4, max_cache_len), self.min_val, dtype=dtype, device=device)
        for r in range(4):
            self.attn4[:, :, r, : r + 1] = 0

        # Static buffers for steady-state 3-token block (1 state + 2 audio)
        self.ids3 = torch.zeros((1, 3), dtype=torch.long, device=device)
        self.pos3 = torch.tensor([4, 5, 6], dtype=torch.long, device=device)
        self.attn3 = torch.full((1, 1, 3, max_cache_len), self.min_val, dtype=dtype, device=device)
        for r in range(3):
            self.attn3[:, :, r, : 5 + r] = 0

        with torch.inference_mode():
            # Warmup & capture step-4 graph
            for _ in range(3):
                _ = model(
                    input_ids=self.ids4,
                    attention_mask=self.attn4,
                    position_ids=self.pos4.unsqueeze(0),
                    cache_position=self.pos4,
                    past_key_values=self.cache,
                    use_cache=True,
                )
            torch.npu.synchronize()
            self.graph4 = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph4):
                self.out4 = model(
                    input_ids=self.ids4,
                    attention_mask=self.attn4,
                    position_ids=self.pos4.unsqueeze(0),
                    cache_position=self.pos4,
                    past_key_values=self.cache,
                    use_cache=True,
                )
            torch.npu.synchronize()

            # Warmup & capture step-3 graph
            for _ in range(3):
                _ = model(
                    input_ids=self.ids3,
                    attention_mask=self.attn3,
                    position_ids=self.pos3.unsqueeze(0),
                    cache_position=self.pos3,
                    past_key_values=self.cache,
                    use_cache=True,
                )
            torch.npu.synchronize()
            self.graph3 = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph3):
                self.out3 = model(
                    input_ids=self.ids3,
                    attention_mask=self.attn3,
                    position_ids=self.pos3.unsqueeze(0),
                    cache_position=self.pos3,
                    past_key_values=self.cache,
                    use_cache=True,
                )
            torch.npu.synchronize()
            self.cache.reset()

    def _last_block(self, output) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Both heads are produced by one captured forward. Copy the selected
        # state scores and materialize the probability before the next replay.
        prob = output.intent_logits[:, -1].float().sigmoid() if has_intent_head(self.model) else None
        return output.logits[:, -1].clone(), prob

    @torch.inference_mode()
    def run_step4(self, tokens4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        torch.npu.set_device(self.device)
        self.ids4.copy_(tokens4)
        self.graph4.replay()
        return self._last_block(self.out4)

    @torch.inference_mode()
    def run_step3(self, tokens3: torch.Tensor, cur_len: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        torch.npu.set_device(self.device)
        self.ids3.copy_(tokens3)
        self.pos3.copy_(self._off3 + cur_len)
        # Vectorized causal mask update on NPU (no host-device sync)
        allow = self._col_idx <= (cur_len + self._row3)
        self.attn3.fill_(self.min_val)
        self.attn3.masked_fill_(allow, 0)
        self.graph3.replay()
        return self._last_block(self.out3)


IDLE_ID, NONIDLE_ID, COMPLETE_ID, INCOMPLETE_ID, BACKCHANNEL_ID = range(len(STATES))


def apply_silent_nonidle_guard(
    raw_logits: torch.Tensor,
    prev_state: torch.Tensor,
    chosen_state: torch.Tensor,
    *,
    forbid_nonidle: bool,
    silent_complete_min_prob: float = 0.05,
) -> tuple[torch.Tensor, bool]:
    """Enforce 5-state FSM silent transitions when Silero confirms prolonged silence.

    When `forbid_nonidle` is True (e.g., on the 2nd+ consecutive wholly-silent 160ms chunk):
    - `nonidle` is disallowed.
    - If `prev_state == nonidle`, the only grammatically valid silent successors are
      `{complete, incomplete}` (choose `complete` iff `p_complete > p_incomplete` and
      `p_complete >= silent_complete_min_prob`, otherwise `incomplete`).
    - Otherwise (`prev_state` in `{-1, idle, complete, incomplete, backchannel}`),
      the only grammatically valid silent successor when `chosen_state == nonidle` is `idle`.
    """
    if not forbid_nonidle:
        return chosen_state, False
    cur_id = int(chosen_state.item())
    prev_id = int(prev_state.item())
    if prev_id == NONIDLE_ID:
        if cur_id in (COMPLETE_ID, INCOMPLETE_ID):
            return chosen_state, False
        probs = torch.softmax(raw_logits[0].float(), dim=-1)
        p_c = float(probs[COMPLETE_ID].item())
        p_inc = float(probs[INCOMPLETE_ID].item())
        target_id = (
            COMPLETE_ID
            if (p_c > p_inc and p_c >= silent_complete_min_prob)
            else INCOMPLETE_ID
        )
        return chosen_state.new_full(chosen_state.shape, target_id), (cur_id == NONIDLE_ID)
    if cur_id != IDLE_ID:
        return chosen_state.new_full(chosen_state.shape, IDLE_ID), (cur_id == NONIDLE_ID)
    return chosen_state, False


class GuardedNativeBlockDecoder(NativeBlockDecoder):
    """NativeBlockDecoder with post-hoc silent-chunk nonidle FSM suppression.

    Preserves unmodified model token IDs in autoregressive KV history (`self.history`)
    so cancelled internal pauses never poison subsequent low-volume speech recognition,
    while tracking `self.effective_previous` to enforce `{complete, incomplete}` / `idle`
    transitions on >=2 consecutive wholly-silent chunks.
    """

    def __init__(self, *args, silent_complete_min_prob: float = 0.05, **kwargs):
        self.silent_complete_min_prob = float(silent_complete_min_prob)
        self._forbid_nonidle_next: bool = False
        self.effective_previous: Optional[torch.Tensor] = None
        self.last_model_state_id: Optional[int] = None
        self.last_coerced_from_nonidle: bool = False
        super().__init__(*args, **kwargs)

    def start_segment(self, header=None):
        super().start_segment(header=header)
        self.effective_previous = self.previous.clone()
        self._forbid_nonidle_next = False
        self.last_model_state_id = None
        self.last_coerced_from_nonidle = False

    def restore_feedback(self, checkpoint, state_id):
        super().restore_feedback(checkpoint, state_id)
        self.effective_previous = self.previous.clone()
        self._forbid_nonidle_next = False
        self.last_model_state_id = None
        self.last_coerced_from_nonidle = False

    def arm_silent_guard(self, forbid_nonidle: bool) -> None:
        self._forbid_nonidle_next = bool(forbid_nonidle)

    @torch.no_grad()
    def push(self, audio_ids, *, speaking=False, live=True):
        forbid_nonidle = self._forbid_nonidle_next
        self._forbid_nonidle_next = False
        eff_prev = (
            self.effective_previous.clone()
            if self.effective_previous is not None
            else self.previous.clone()
        )
        chosen, raw = super().push(audio_ids, speaking=speaking, live=live)
        if self.with_intent:
            self.last_model_state_id = int(raw.argmax(-1).item())
            self.effective_previous = chosen
            return chosen, raw
        self.last_model_state_id = int(chosen.item())
        guarded, coerced = apply_silent_nonidle_guard(
            raw,
            eff_prev,
            chosen,
            forbid_nonidle=forbid_nonidle,
            silent_complete_min_prob=self.silent_complete_min_prob,
        )
        self.effective_previous = guarded
        self.last_coerced_from_nonidle = coerced
        return guarded, raw


class GraphBlockDecoder:
    """Drop-in NPUGraph + StaticCache replacement for soulx_swift.model.NativeBlockDecoder."""

    def __init__(
        self,
        slot: GraphQwenSlot,
        model: SoulXQwen3ForStatePrediction,
        complete_bias: float = 0.0,
        *,
        nonidle_min_complete_prob: float = 0.0,
        raw_complete_threshold: Optional[float] = None,
        finalize_mode: str = "raw",
        idle_threshold: float = 0.75,
        minimal_fsm: bool = False,
        allowed_next: Optional[torch.Tensor] = None,
        force_first_nonidle: bool = False,
        silent_complete_min_prob: float = 0.05,
        accept_intent_threshold: float | None = None,
    ):
        self.slot = slot
        self.model = model
        self.with_intent = has_intent_head(model)
        self.intent_gate = IntentGate(getattr(model.config, "soulx_intent", None), accept_intent_threshold)
        if self.with_intent:
            check_four_state_options(
                finalize_mode, complete_bias, nonidle_min_complete_prob, raw_complete_threshold,
                idle_threshold, minimal_fsm, allowed_next, force_first_nonidle,
            )
        elif self.intent_gate.accept is not None:
            raise ValueError("Intent threshold requires an intent head")
        self.complete_bias = complete_bias
        self.nonidle_min_complete_prob = nonidle_min_complete_prob
        self.raw_complete_threshold = raw_complete_threshold
        self.finalize_mode = finalize_mode
        self.idle_threshold = idle_threshold
        self.minimal_fsm = minimal_fsm
        self.allowed_next = allowed_next
        self.force_first_nonidle = force_first_nonidle
        self.silent_complete_min_prob = float(silent_complete_min_prob)
        self._forbid_nonidle_next: bool = False
        self.effective_previous: Optional[torch.Tensor] = None
        self.last_model_state_id: Optional[int] = None
        self.last_coerced_from_nonidle: bool = False

        layout = model.config.soulx_layout
        device = slot.device
        self.header = torch.tensor([layout["header_token_ids"]], device=device, dtype=torch.long)
        self.state_ids = torch.tensor(layout["state_token_ids"], device=device, dtype=torch.long)
        self.max_cache_len = slot.max_cache_len
        self.start_segment()

    def start_segment(self, header=None):
        self.intent_gate.reset()
        self.history = self.header if header is None else header
        self.previous = self.history.new_full((1,), -1)
        self.effective_previous = self.previous.clone()
        self.cur_len = 0
        self.last_intent_prob = self.last_intent_suppressed = None
        self._forbid_nonidle_next = False
        self.last_model_state_id = None
        self.last_coerced_from_nonidle = False

    def feedback_checkpoint(self):
        # Zero-copy checkpoint: StaticCache entries beyond cur_len are masked out on restore.
        return (self.cur_len, None)

    def restore_feedback(self, checkpoint, state_id):
        if self.with_intent and state_id not in range(4):
            raise ValueError("Feedback must be a four-state ID")
        length, _ = checkpoint
        self.cur_len = int(length)
        self.last_intent_prob = self.last_intent_suppressed = None
        self.previous = self.previous.new_full((1,), state_id)
        self.effective_previous = self.previous.clone()
        self.history = self.state_ids[self.previous, None]
        self._forbid_nonidle_next = False
        self.last_model_state_id = None
        self.last_coerced_from_nonidle = False

    def arm_silent_guard(self, forbid_nonidle: bool) -> None:
        self._forbid_nonidle_next = bool(forbid_nonidle)

    @torch.inference_mode()
    def push(self, audio_ids: torch.Tensor, *, speaking: bool = False, live: bool = True):
        if audio_ids.shape != (1, 2):
            raise ValueError("Expected two native audio token IDs with shape [1, 2]")
        forbid_nonidle = self._forbid_nonidle_next
        self._forbid_nonidle_next = False
        model_prev = self.previous.clone()
        eff_prev = (
            self.effective_previous.clone()
            if self.effective_previous is not None
            else model_prev
        )
        step_tokens = torch.cat((self.history, audio_ids), dim=1)
        n = int(step_tokens.shape[1])
        if self.cur_len == 0 and n == 4:
            raw, self.last_intent_prob = self.slot.run_step4(step_tokens)
            self.cur_len = 4
        elif n == 3 and self.cur_len + 3 <= self.max_cache_len:
            raw, self.last_intent_prob = self.slot.run_step3(step_tokens, self.cur_len)
            self.cur_len += 3
        else:
            raise ValueError(
                f"GraphBlockDecoder capacity/shape exceeded: cur_len={self.cur_len}, n={n}, max={self.max_cache_len}"
            )
        if self.with_intent:
            chosen, self.last_intent_suppressed = self.intent_gate.decide(
                raw, self.last_intent_prob, self.complete_bias, live=live
            )
            self.last_model_state_id = int(raw.argmax(-1).item())
            self.previous = self.effective_previous = chosen
            self.history = self.state_ids[chosen, None]
            return chosen, raw
        chosen = next_states(
            raw,
            model_prev,
            self.complete_bias,
            self.nonidle_min_complete_prob,
            speaking=speaking,
            raw_complete_threshold=self.raw_complete_threshold,
            finalize_mode=self.finalize_mode,
            idle_threshold=self.idle_threshold,
            minimal_fsm=self.minimal_fsm,
            allowed_next=self.allowed_next,
            force_first_nonidle=self.force_first_nonidle,
        )
        self.previous = chosen
        self.history = self.state_ids[chosen, None]
        self.last_model_state_id = int(chosen.item())
        guarded, coerced = apply_silent_nonidle_guard(
            raw,
            eff_prev,
            chosen,
            forbid_nonidle=forbid_nonidle,
            silent_complete_min_prob=self.silent_complete_min_prob,
        )
        self.effective_previous = guarded
        self.last_coerced_from_nonidle = coerced
        return guarded, raw


class SharedModels:
    """Shared read-only WhisperVQ + Qwen3 models with NPUGraph acceleration and slot pooling."""

    def __init__(
        self,
        checkpoint_dir: Path,
        glm_tokenizer_dir: Path,
        silero_jit_path: Path,
        encoder_device: str,
        decoder_device: str,
        dtype_name: str = "bfloat16",
        encoder_dtype_name: str = "float32",
        fsm_table_path: Optional[Path] = None,
        use_npu_graph: bool = True,
        graph_slots: int = 2,
        max_cache_len: int = 1024,
    ):
        from glm_speech_tokenizer.modeling_whisper import WhisperVQEncoder

        self.checkpoint_dir = checkpoint_dir
        self.glm_tokenizer_dir = glm_tokenizer_dir
        self.silero_jit_path = silero_jit_path
        self.encoder_device = encoder_device
        self.decoder_device = decoder_device
        self.dtype_name = dtype_name
        self.encoder_dtype_name = encoder_dtype_name
        self.dtype = getattr(torch, dtype_name)
        self.encoder_dtype = getattr(torch, encoder_dtype_name)
        self.use_npu_graph = (
            use_npu_graph
            and decoder_device.startswith("npu")
            and hasattr(torch, "npu")
            and hasattr(torch.npu, "NPUGraph")
        )
        self.max_cache_len = max_cache_len

        if decoder_device.startswith("npu") and hasattr(torch, "npu"):
            torch.npu.config.allow_internal_format = False
            torch.npu.set_compile_mode(jit_compile=False)
            torch.npu.set_device(decoder_device)

        logger.info("Loading Silero VAD bytes from %s", silero_jit_path)
        self.silero_bytes = silero_jit_path.read_bytes()
        test_vad = self.new_silero_vad()
        with torch.inference_mode():
            _ = float(test_vad(torch.zeros(SILERO_FRAME, dtype=torch.float32), RATE).item())
        logger.info("Silero VAD verified on CPU.")

        attn_impl = "eager" if self.use_npu_graph else None
        logger.info(
            "Loading Qwen3 state checkpoint from %s onto %s (%s, attn=%s)",
            checkpoint_dir,
            decoder_device,
            dtype_name,
            attn_impl or "default",
        )
        load_kwargs: dict[str, Any] = {
            "dtype": self.dtype,
            "local_files_only": True,
        }
        if attn_impl is not None:
            load_kwargs["attn_implementation"] = attn_impl
        self.state_model = (
            SoulXQwen3ForStatePrediction.from_pretrained(str(checkpoint_dir), **load_kwargs)
            .to(decoder_device)
            .eval()
        )
        self.layout = self.state_model.config.soulx_layout
        if tuple(self.layout["states"]) != STATES:
            raise ValueError(f"Unexpected state ordering: {self.layout['states']}")
        self.audio_token_table = torch.tensor(
            self.layout["audio_token_ids"],
            device=decoder_device,
            dtype=torch.long,
        )
        self.expected_codebook_sha256 = getattr(
            self.state_model.config, "soulx_export", {}
        ).get("codebook_sha256")
        self.max_position_embeddings = int(
            self.state_model.config.max_position_embeddings
        )

        self.allowed_next = None
        self.fsm_table_path = fsm_table_path
        if fsm_table_path is not None:
            table = json.loads(fsm_table_path.read_text(encoding="utf-8"))
            self.allowed_next = allowed_state_mask(table, device=decoder_device)

        logger.info(
            "Loading GLM WhisperVQEncoder from %s onto %s (%s)",
            glm_tokenizer_dir,
            encoder_device,
            encoder_dtype_name,
        )
        encoder = WhisperVQEncoder.from_pretrained(
            str(glm_tokenizer_dir),
            local_files_only=True,
        )
        q_block = getattr(encoder.config, "quantize_causal_block_size", None)
        if q_block != 12:
            logger.warning(
                "WhisperVQEncoder quantize_causal_block_size=%s (expected 12 for trained SoulX alignment!)",
                q_block,
            )
        else:
            logger.info("WhisperVQEncoder quantize_causal_block_size=12 verified.")
        extractor = WhisperFeatureExtractor.from_pretrained(
            str(glm_tokenizer_dir),
            local_files_only=True,
        )
        self.whisper_blocks = WhisperVQBlocks(encoder, extractor, "cpu")
        self.codebook_sha256 = self.whisper_blocks.codebook_sha256
        self.codebook_verified = (
            self.expected_codebook_sha256 is None
            or self.codebook_sha256 == self.expected_codebook_sha256
        )
        if not self.codebook_verified:
            raise ValueError(
                f"GLM codebook SHA256 mismatch! "
                f"encoder={self.codebook_sha256}, checkpoint={self.expected_codebook_sha256}"
            )
        logger.info("GLM codebook SHA256 verified: %s", self.codebook_sha256)

        self.whisper_blocks.encoder = (
            self.whisper_blocks.encoder.to(
                device=encoder_device, dtype=self.encoder_dtype
            ).eval()
        )
        self.whisper_blocks.device = encoder_device

        self.graph_encoder = (
            NPUGraphWhisperEncoder(self.whisper_blocks, encoder_device)
            if self.use_npu_graph
            else None
        )
        self.whisper_graph_enabled = bool(
            self.graph_encoder is not None and self.graph_encoder.use_graph
        )

        self._free_slots: list[GraphQwenSlot] = []
        self._total_slots = 0
        if self.use_npu_graph and graph_slots > 0:
            t0 = time.perf_counter()
            for idx in range(graph_slots):
                slot = GraphQwenSlot(
                    idx, self.state_model, decoder_device, self.dtype, max_cache_len
                )
                self._free_slots.append(slot)
            self._total_slots = len(self._free_slots)
            logger.info(
                "Captured %d Qwen3 StaticCache+NPUGraph slot(s) (max_len=%d) in %.1f ms",
                self._total_slots,
                max_cache_len,
                (time.perf_counter() - t0) * 1000.0,
            )

        self.infer_lock = asyncio.Lock()
        self._warmup()

    def acquire_graph_slot(self) -> Optional[GraphQwenSlot]:
        if self._free_slots:
            return self._free_slots.pop()
        return None

    def release_graph_slot(self, slot: Optional[GraphQwenSlot]) -> None:
        if slot is not None:
            self._free_slots.append(slot)

    def new_silero_vad(self):
        vad = torch.jit.load(io.BytesIO(self.silero_bytes), map_location="cpu").eval()
        vad.reset_states()
        return vad

    @torch.inference_mode()
    def _warmup(self) -> None:
        t0 = time.perf_counter()
        dummy_window = np.zeros(HISTORY + BLOCK + AHEAD, dtype=np.float32)
        codes = self.encode_window(dummy_window)
        native_ids = self.map_code_pair(codes)
        slot = self.acquire_graph_slot()
        warmup_bias = 0.0 if has_intent_head(self.state_model) else 1.25
        if slot is not None:
            dec = GraphBlockDecoder(slot, self.state_model, complete_bias=warmup_bias)
            dec.start_segment()
            _ = dec.push(native_ids, speaking=False)
            _ = dec.push(native_ids, speaking=True)
            self.release_graph_slot(slot)
        else:
            dec = NativeBlockDecoder(self.state_model, complete_bias=warmup_bias)
            dec.start_segment()
            _ = dec.push(native_ids, speaking=False)
            _ = dec.push(native_ids, speaking=True)
        device_sync(self.encoder_device)
        if self.decoder_device != self.encoder_device:
            device_sync(self.decoder_device)
        logger.info(
            "Warmup complete in %.1f ms (dummy codes=%s, whisper_graph=%s, qwen_slots=%d)",
            (time.perf_counter() - t0) * 1000.0,
            codes,
            self.whisper_graph_enabled,
            self._total_slots,
        )

    @torch.inference_mode()
    def encode_window(self, window: np.ndarray) -> list[int]:
        if self.graph_encoder is not None:
            return self.graph_encoder.encode_window(window)
        return self.whisper_blocks([window])[0]

    def map_code_pair(self, pair: list[int]) -> torch.Tensor:
        idx = torch.tensor([pair], device=self.audio_token_table.device, dtype=torch.long)
        return self.audio_token_table[idx]


class StreamingSemanticVADSession:
    """Causal per-connection streaming pipeline: SileroStartGate -> WhisperVQ -> GraphBlockDecoder -> StateStream."""

    def __init__(self, session_id: str, shared: SharedModels, cfg: SessionConfig):
        self.session_id = session_id
        self.shared = shared
        self.cfg = cfg.for_model(shared.state_model)
        self.vad = shared.new_silero_vad()
        self.graph_slot = shared.acquire_graph_slot()
        self.reset()

    def close(self) -> None:
        if self.graph_slot is not None:
            self.shared.release_graph_slot(self.graph_slot)
            self.graph_slot = None

    def reset(self) -> None:
        self.vad.reset_states()
        self.gate = SileroStartGate(
            threshold=self.cfg.vad_threshold,
            min_silence_ms=self.cfg.min_silence_ms,
            pre_roll_ms=self.cfg.pre_roll_ms,
        )
        self._pending_transitions: list[dict[str, Any]] = []
        allowed_next = (
            None if self.cfg.finalize_mode == "argmax" else self.shared.allowed_next
        )
        if self.graph_slot is not None:
            self.decoder = GraphBlockDecoder(
                self.graph_slot,
                self.shared.state_model,
                accept_intent_threshold=self.cfg.accept_intent_threshold,
                complete_bias=self.cfg.complete_bias,
                nonidle_min_complete_prob=self.cfg.nonidle_min_complete_prob,
                raw_complete_threshold=self.cfg.raw_complete_threshold,
                finalize_mode=self.cfg.finalize_mode,
                idle_threshold=self.cfg.idle_threshold,
                minimal_fsm=self.cfg.minimal_fsm,
                allowed_next=allowed_next,
                force_first_nonidle=self.cfg.force_first_nonidle,
                silent_complete_min_prob=self.cfg.silent_complete_min_prob,
            )
            self.max_round_tokens = self.graph_slot.max_cache_len
        else:
            self.decoder = GuardedNativeBlockDecoder(
                self.shared.state_model,
                accept_intent_threshold=self.cfg.accept_intent_threshold,
                complete_bias=self.cfg.complete_bias,
                nonidle_min_complete_prob=self.cfg.nonidle_min_complete_prob,
                raw_complete_threshold=self.cfg.raw_complete_threshold,
                finalize_mode=self.cfg.finalize_mode,
                idle_threshold=self.cfg.idle_threshold,
                minimal_fsm=self.cfg.minimal_fsm,
                allowed_next=allowed_next,
                force_first_nonidle=self.cfg.force_first_nonidle,
                silent_complete_min_prob=self.cfg.silent_complete_min_prob,
            )
            self.max_round_tokens = self.shared.max_position_embeddings

        intent_config = getattr(self.shared.state_model.config, "soulx_intent", None)
        self.intent_v2 = bool(intent_config and intent_config["version"] == 2)
        self.stream = StateStream(
            self.cfg.hold_ms,
            decoder=self.decoder,
            barge_in_threshold=self.cfg.barge_in_threshold if self.intent_v2 else None,
            cancel_feedback=self.cfg.cancel_feedback,
            reset_on_confirm=(self.cfg.segment_mode == "silero-rounds"),
            speaking_source=self.cfg.speaking_source,
            hold_scope=self.cfg.hold_scope,
            reset_on_candidate=self.cfg.reset_on_candidate,
            cancel_while_voiced=self.cfg.cancel_while_voiced,
            on_transition=self._on_transition,
        )

        self._tail_pcm = np.zeros(0, dtype=np.float32)
        self.total_samples_received = 0
        self.total_samples_vad = 0

        self._round_pcm = np.zeros(0, dtype=np.float32)
        self._round_pcm_offset = 0
        self._round_start_ms = 0.0
        self._round_detected_ms = 0.0
        self._block_cursor = 0
        self._vad_history: list[tuple[float, bool]] = []
        self._last_voiced_ms: Optional[float] = None
        self._consec_silent_chunks: int = 0
        self._round_infer_ms: list[float] = []
        self._session_infer_ms: list[float] = []
        self._last_block_infer_ms: Optional[float] = None

        # Confidence-adaptive incomplete silence fallback & auto KV cleanup state
        self._has_speech_in_round: bool = False
        self._turn_emitted_since_speech: bool = False
        self._backchannel_pause: bool = False
        self._fallback_deadline_ms: Optional[float] = None
        self._fallback_max_pc: float = 0.0
        self._fallback_wait_ms: Optional[float] = None
        self._fallback_reason: str = "incomplete_adaptive_timeout"
        self._fallback_anchor_voiced_ms: Optional[float] = None
        self._fallback_block_index: int = 0
        self._post_turn_reset_deadline_ms: Optional[float] = None

        if self.cfg.segment_mode == "continuous":
            self.stream.start_segment(0.0)
            self._round_start_ms = 0.0
            self._round_detected_ms = 0.0

    def _compute_adaptive_wait_ms(self, score: float) -> float:
        tmax = float(self.cfg.incomplete_timeout_max_ms)
        tmin = min(float(self.cfg.incomplete_timeout_min_ms), tmax)
        pref = max(1e-6, float(self.cfg.incomplete_timeout_pref))
        gamma = max(1e-6, float(self.cfg.incomplete_timeout_gamma))
        ratio = min(1.0, max(0.0, float(score) / pref))
        return round(tmax - (tmax - tmin) * (ratio ** gamma), 2)

    def _clear_fallback(self, *, emit_cancel_at: Optional[float] = None, reason: Optional[str] = None) -> None:
        if self._fallback_deadline_ms is not None and emit_cancel_at is not None and self.cfg.emit_transitions:
            self._pending_transitions.append(
                {
                    "kind": "fallback_cancel",
                    "round_index": self.stream.round_index,
                    "block_index": self._fallback_block_index,
                    "at_ms": round(emit_cancel_at, 2),
                    "deadline_ms": round(self._fallback_deadline_ms, 2),
                    "reason": reason or "speech_resumed",
                    "trigger_p_complete": round(self._fallback_max_pc, 4),
                    "adaptive_wait_ms": self._fallback_wait_ms,
                }
            )
        self._fallback_deadline_ms = None
        self._fallback_max_pc = 0.0
        self._fallback_wait_ms = None
        self._fallback_anchor_voiced_ms = None

    def _maybe_fire_fallback(self, now_ms: float) -> list[dict[str, Any]]:
        if (
            self._fallback_deadline_ms is None
            or self._turn_emitted_since_speech
            or self.stream.pending is not None
            or now_ms < self._fallback_deadline_ms
        ):
            return []
        dl = float(self._fallback_deadline_ms)
        anchor = (
            float(self._fallback_anchor_voiced_ms)
            if self._fallback_anchor_voiced_ms is not None
            else (self._last_voiced_ms if self._last_voiced_ms is not None else dl)
        )
        wait_ms = (
            float(self._fallback_wait_ms)
            if self._fallback_wait_ms is not None
            else round(dl - anchor, 2)
        )
        rstats = _infer_stats(self._round_infer_ms)
        ev = {
            "type": "turn_complete",
            "reason": self._fallback_reason,
            "session_id": self.session_id,
            "round_index": self.stream.round_index,
            "block_index": self._fallback_block_index,
            "event_ms": round(anchor, 2),
            "available_ms": round(anchor, 2),
            "deadline_ms": round(dl, 2),
            "confirmed_ms": round(dl, 2),
            "hold_ms": self.cfg.hold_ms,
            "adaptive_wait_ms": round(wait_ms, 2),
            "trigger_p_complete": round(self._fallback_max_pc, 4),
            "exclude_nonidle": bool(self.cfg.incomplete_timeout_exclude_nonidle),
            "gamma": float(self.cfg.incomplete_timeout_gamma),
            "last_voiced_ms": round(anchor, 2),
            "candidate_latency_ms": 0.0,
            "judgment_latency_ms": round(dl - anchor, 2),
            "last_block_infer_ms": (
                round(self._last_block_infer_ms, 2)
                if self._last_block_infer_ms is not None
                else None
            ),
            "round_mean_infer_ms": rstats["mean"],
            "round_p50_infer_ms": rstats["p50"],
            "round_p90_infer_ms": rstats["p90"],
            "round_blocks": rstats["count"],
            "ts": time.time(),
        }
        reason = self._fallback_reason
        self._turn_emitted_since_speech = True
        self._clear_fallback()
        if self.cfg.segment_mode == "silero-rounds" and self.stream.segment_active:
            if not self.gate.in_round:
                ridx = self.stream.round_index
                self.stream.end_segment(reason=reason)
                self._has_speech_in_round = False
                self._backchannel_pause = False
                self._consec_silent_chunks = 0
                self._post_turn_reset_deadline_ms = None
                if self.cfg.emit_transitions:
                    self._pending_transitions.append(
                        {
                            "kind": "kv_reset",
                            "round_index": ridx,
                            "at_ms": round(dl, 2),
                            "reason": reason,
                        }
                    )
            else:
                # Silero min_silence_ms not yet elapsed (e.g. custom p_ref=0.50);
                # defer KV reset until Silero gate exits in_round.
                min_defer = max(64.0, float(self.cfg.min_silence_ms) - (dl - anchor) + 32.0)
                self._post_turn_reset_deadline_ms = dl + min_defer
        out = [ev]
        out.extend(self._drain_transitions())
        return out

    def _maybe_auto_reset_kv(self, now_ms: float) -> list[dict[str, Any]]:
        """Auto-clear KV cache after post-turn silence or prolonged idle/backchannel silence."""
        if (
            self.cfg.segment_mode != "silero-rounds"
            or not self.stream.segment_active
            or self.gate.in_round
        ):
            return []
        reset_reason: Optional[str] = None
        if (
            self._post_turn_reset_deadline_ms is not None
            and now_ms >= self._post_turn_reset_deadline_ms
            and self.stream.pending is None
        ):
            reset_reason = "post_turn_silence_reset"
        elif (
            self.cfg.idle_reset_silence_ms > 0
            and self.stream.pending is None
            and self._fallback_deadline_ms is None
        ):
            anchor = (
                self._last_voiced_ms
                if self._last_voiced_ms is not None
                else self._round_detected_ms
            )
            if now_ms - anchor >= float(self.cfg.idle_reset_silence_ms):
                reset_reason = "idle_silence_reset"
        if reset_reason is None:
            return []
        ridx = self.stream.round_index
        self.stream.end_segment(reason=reset_reason)
        self._post_turn_reset_deadline_ms = None
        self._has_speech_in_round = False
        self._backchannel_pause = False
        self._consec_silent_chunks = 0
        self._clear_fallback()
        if self.cfg.emit_transitions:
            self._pending_transitions.append(
                {
                    "kind": "kv_reset",
                    "round_index": ridx,
                    "at_ms": round(now_ms, 2),
                    "reason": reset_reason,
                }
            )
        return self._drain_transitions()

    def _on_transition(self, item: dict[str, Any]) -> None:
        event = dict(item)
        event.setdefault("round_index", self.stream.round_index)
        if self._last_voiced_ms is not None:
            event["last_voiced_ms"] = round(self._last_voiced_ms, 2)
            avail = event.get("available_ms")
            if avail is not None:
                event["candidate_latency_ms"] = round(float(avail) - self._last_voiced_ms, 2)
        self._pending_transitions.append(event)

    def _drain_transitions(self) -> list[dict[str, Any]]:
        if not self._pending_transitions:
            return []
        items = self._pending_transitions
        self._pending_transitions = []
        if not self.cfg.emit_transitions:
            return []
        return [{"type": "transition", "session_id": self.session_id, **it} for it in items]

    def _format_confirmed(self, confirmed: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        rstats = _infer_stats(self._round_infer_ms)
        lv = self._last_voiced_ms
        for ev in confirmed:
            if self._turn_emitted_since_speech:
                continue
            self._turn_emitted_since_speech = True
            self._clear_fallback()
            avail_ms = float(ev["available_ms"])
            conf_ms = float(ev["confirmed_ms"])
            if (
                self.cfg.segment_mode == "silero-rounds"
                and self.cfg.post_turn_reset_silence_ms > 0
            ):
                self._post_turn_reset_deadline_ms = conf_ms + float(
                    self.cfg.post_turn_reset_silence_ms
                )
            cand_lat = round(avail_ms - lv, 2) if lv is not None else None
            judge_lat = round(conf_ms - lv, 2) if lv is not None else None
            out.append(
                {
                    "type": "turn_complete",
                    "reason": "semantic_complete",
                    "session_id": self.session_id,
                    "round_index": ev.get("round_index", self.stream.round_index),
                    "block_index": ev["block_index"],
                    "event_ms": ev["event_ms"],
                    "available_ms": ev["available_ms"],
                    "deadline_ms": ev["deadline_ms"],
                    "confirmed_ms": ev["confirmed_ms"],
                    "hold_ms": self.cfg.hold_ms,
                    "last_voiced_ms": round(lv, 2) if lv is not None else None,
                    "candidate_latency_ms": cand_lat,
                    "judgment_latency_ms": judge_lat,
                    "last_block_infer_ms": (
                        round(self._last_block_infer_ms, 2)
                        if self._last_block_infer_ms is not None
                        else None
                    ),
                    "round_mean_infer_ms": rstats["mean"],
                    "round_p50_infer_ms": rstats["p50"],
                    "round_p90_infer_ms": rstats["p90"],
                    "round_blocks": rstats["count"],
                    "ts": time.time(),
                }
            )
        return out

    def _extract_block_window(self, block_idx: int, extra_tail: Optional[np.ndarray] = None) -> np.ndarray:
        pos = block_idx * BLOCK
        left = pos - HISTORY
        right = pos + BLOCK + AHEAD
        buf = (
            np.concatenate((self._round_pcm, extra_tail))
            if extra_tail is not None and extra_tail.size > 0
            else self._round_pcm
        )
        buf_start = self._round_pcm_offset
        buf_end = buf_start + len(buf)

        slice_left = max(buf_start, left)
        slice_right = min(buf_end, right)
        pad_left = max(0, slice_left - left)
        pad_right = max(0, right - slice_right)
        if slice_right > slice_left:
            chunk = buf[slice_left - buf_start : slice_right - buf_start]
        else:
            chunk = np.zeros(0, dtype=np.float32)
        if pad_left or pad_right:
            return np.pad(chunk, (pad_left, pad_right))
        return chunk

    def _trim_round_pcm(self) -> None:
        next_pos = self._block_cursor * BLOCK
        keep_from = max(0, next_pos - HISTORY)
        drop = keep_from - self._round_pcm_offset
        if drop > RATE:
            self._round_pcm = self._round_pcm[drop:].copy()
            self._round_pcm_offset += drop

    def _speaking_at(self, t_ms: float) -> bool:
        if self.cfg.speaking_source != "vad":
            return False
        voiced = False
        for frame_end_ms, v in self._vad_history:
            if frame_end_ms <= t_ms:
                voiced = v
            else:
                break
        return voiced

    def _push_one_block(
        self,
        block_idx: int,
        available_ms: float,
        extra_tail: Optional[np.ndarray] = None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if 3 * (block_idx + 1) + 4 > self.max_round_tokens:
            logger.warning(
                "Session %s round %d reached cache capacity (%d); resetting round.",
                self.session_id,
                self.stream.round_index,
                self.max_round_tokens,
            )
            self.stream.end_segment(reason="capacity_reset")
            self._consec_silent_chunks = 0
            return messages

        at_ms = max(available_ms, self._round_detected_ms, self.stream.now_ms)
        deadline = self.stream.deadline_ms
        if deadline is not None and deadline <= at_ms:
            confirmed = self.stream.advance(deadline)
            messages.extend(self._drain_transitions())
            messages.extend(self._format_confirmed(confirmed))
            if not self.stream.segment_active:
                return messages

        warmup = (
            self.cfg.segment_mode != "continuous"
            and self._round_start_ms + (block_idx + 1) * 160 <= self._round_detected_ms - 32
        )
        if available_ms < self._round_detected_ms:
            speaking = self._speaking_at(available_ms)
        else:
            speaking = self.stream.speaking

        block_start_ms = self._round_start_ms + block_idx * 160.0
        is_wholly_silent = (
            not warmup
            and not speaking
            and self._last_voiced_ms is not None
            and self._last_voiced_ms >= self._round_start_ms
            and block_start_ms >= self._last_voiced_ms - 1e-3
        )
        if is_wholly_silent:
            self._consec_silent_chunks += 1
        else:
            self._consec_silent_chunks = 0

        forbid_nonidle = (
            is_wholly_silent
            and self.cfg.max_silent_nonidle_chunks >= 0
            and self._consec_silent_chunks > self.cfg.max_silent_nonidle_chunks
        )

        t0 = time.perf_counter()
        window = self._extract_block_window(block_idx, extra_tail=extra_tail)
        codes = self.shared.encode_window(window)
        native_ids = self.shared.map_code_pair(codes)
        round_idx_before = self.stream.round_index
        previous_state = self.stream.previous
        self.decoder.arm_silent_guard(forbid_nonidle)
        try:
            state_t, raw_logits, reported_id, confirmed = self.stream.push(
                native_ids,
                at_ms,
                warmup=warmup,
                speaking=speaking,
            )
        finally:
            self.decoder.arm_silent_guard(False)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        self._last_block_infer_ms = infer_ms
        self._round_infer_ms.append(infer_ms)
        self._session_infer_ms.append(infer_ms)
        if len(self._session_infer_ms) > 2000:
            self._session_infer_ms = self._session_infer_ms[-1000:]
        sstats = _infer_stats(self._session_infer_ms)

        messages.extend(self._drain_transitions())
        if state_t is not None and raw_logits is not None:
            logits_cpu = raw_logits[0].float().cpu()
            probs_cpu = torch.softmax(logits_cpu, dim=-1)
            raw_id = int(state_t.item())
            raw_name = STATES[raw_id]
            coerced_from_nonidle = bool(self.decoder.last_coerced_from_nonidle)
            model_raw_id = (
                int(self.decoder.last_model_state_id)
                if self.decoder.last_model_state_id is not None
                else raw_id
            )
            model_raw_name = STATES[model_raw_id]
            intent_fields = {}
            if self.decoder.with_intent:
                p = float(self.stream.last_intent_prob.item())
                threshold = self.cfg.barge_in_threshold
                if self.intent_v2:
                    threshold = self.stream.barge_in_threshold
                    eligible = self.stream.last_barge_in_eligible
                    candidate = self.stream.last_barge_in_triggered
                else:
                    # V1 masked the first N and had a per-block candidate.
                    eligible = not warmup and previous_state == raw_id == NONIDLE_ID
                    candidate = eligible and threshold is not None and p >= threshold
                intent_fields = {
                    "intent_prob": p,
                    "intent_suppressed": bool(self.stream.last_intent_suppressed.item()),
                    "barge_in_eligible": eligible,
                    "barge_in_candidate": None if threshold is None else candidate,
                }
                if self.intent_v2:
                    intent_fields["barge_in_active"] = (
                        None if threshold is None else self.stream.last_barge_in_active
                    )

            # Update confidence-adaptive incomplete silence timeout (non-warmup blocks only)
            if not warmup:
                if raw_name == "nonidle":
                    if speaking:
                        self._has_speech_in_round = True
                        self._turn_emitted_since_speech = False
                        self._backchannel_pause = False
                        self._post_turn_reset_deadline_ms = None
                        self._clear_fallback(emit_cancel_at=at_ms, reason="nonidle")
                elif raw_name == "complete" or self.stream.pending is not None:
                    self._clear_fallback()
                elif raw_name == "backchannel":
                    self._backchannel_pause = True
                    self._clear_fallback(emit_cancel_at=at_ms, reason="backchannel")
                elif (
                    self.cfg.incomplete_timeout_max_ms > 0
                    and self._has_speech_in_round
                    and not self._turn_emitted_since_speech
                    and not self._backchannel_pause
                    and not speaking
                    and not confirmed
                ):
                    anchor = self._last_voiced_ms if self._last_voiced_ms is not None else at_ms
                    if raw_name == "incomplete":
                        pc_raw = float(probs_cpu[2])
                        if self.cfg.incomplete_timeout_exclude_nonidle and not coerced_from_nonidle:
                            p_nonidle = float(probs_cpu[1])
                            pc = min(1.0, pc_raw / max(1.0 - p_nonidle, 1e-6))
                        else:
                            pc = pc_raw
                        new_max_pc = max(self._fallback_max_pc, pc)
                        wait_ms = self._compute_adaptive_wait_ms(new_max_pc)
                        new_dl = anchor + wait_ms
                        if self._fallback_deadline_ms is None or new_dl < self._fallback_deadline_ms:
                            self._fallback_max_pc = new_max_pc
                            self._fallback_wait_ms = wait_ms
                            self._fallback_deadline_ms = new_dl
                            self._fallback_reason = "incomplete_adaptive_timeout"
                            self._fallback_anchor_voiced_ms = anchor
                            self._fallback_block_index = block_idx
                            if self.cfg.emit_transitions:
                                self._pending_transitions.append(
                                    {
                                        "kind": "fallback_arm",
                                        "round_index": round_idx_before,
                                        "block_index": block_idx,
                                        "at_ms": round(at_ms, 2),
                                        "deadline_ms": round(new_dl, 2),
                                        "last_voiced_ms": round(anchor, 2),
                                        "trigger_p_complete": round(new_max_pc, 4),
                                        "trigger_p_complete_raw": round(pc_raw, 4),
                                        "exclude_nonidle": bool(
                                            self.cfg.incomplete_timeout_exclude_nonidle
                                            and not coerced_from_nonidle
                                        ),
                                        "coerced_from_nonidle": coerced_from_nonidle,
                                        "gamma": float(self.cfg.incomplete_timeout_gamma),
                                        "adaptive_wait_ms": wait_ms,
                                        "reason": "incomplete_adaptive_timeout",
                                    }
                                )
                    elif raw_name == "idle" and self._fallback_deadline_ms is None:
                        wait_ms = float(self.cfg.incomplete_timeout_max_ms)
                        new_dl = anchor + wait_ms
                        self._fallback_max_pc = 0.0
                        self._fallback_wait_ms = wait_ms
                        self._fallback_deadline_ms = new_dl
                        self._fallback_reason = "silence_max_timeout"
                        self._fallback_anchor_voiced_ms = anchor
                        self._fallback_block_index = block_idx

            messages.extend(self._drain_transitions())
            event_ms = self._round_start_ms + block_idx * 160 + 40
            messages.append(
                {
                    "type": "state",
                    "session_id": self.session_id,
                    "round_index": round_idx_before,
                    "block_index": block_idx,
                    "event_ms": round(event_ms, 2),
                    "available_ms": round(at_ms, 2),
                    "audio_clock_ms": round(self.total_samples_received / 16.0, 2),
                    "last_voiced_ms": (
                        round(self._last_voiced_ms, 2)
                        if self._last_voiced_ms is not None
                        else None
                    ),
                    "raw_state": raw_name,
                    "raw_state_id": raw_id,
                    "model_raw_state": model_raw_name,
                    "model_raw_state_id": model_raw_id,
                    **intent_fields,
                    "silent_coerced": coerced_from_nonidle,
                    "consec_silent_chunks": self._consec_silent_chunks,
                    "reported_state": STATES[int(reported_id)],
                    "reported_state_id": int(reported_id),
                    "probs": {
                        name: round(float(probs_cpu[i]), 5)
                        for i, name in enumerate(STATES[: len(probs_cpu)])
                    },
                    "logits": [round(float(x), 4) for x in logits_cpu.tolist()],
                    "audio_codes": codes,
                    "warmup": warmup,
                    "speaking": bool(speaking),
                    "segment_active": bool(self.stream.segment_active),
                    "pending_deadline_ms": self.stream.deadline_ms,
                    "fallback_deadline_ms": (
                        round(self._fallback_deadline_ms, 2)
                        if self._fallback_deadline_ms is not None
                        else None
                    ),
                    "inference_ms": round(infer_ms, 2),
                    "session_p50_infer_ms": sstats["p50"],
                    "session_p90_infer_ms": sstats["p90"],
                    "graph_mode": self.graph_slot is not None,
                    "ts": time.time(),
                }
            )
        messages.extend(self._format_confirmed(confirmed))
        messages.extend(self._maybe_fire_fallback(at_ms))
        return messages

    def process_pcm(self, pcm_f32: np.ndarray) -> list[dict[str, Any]]:
        if pcm_f32.size == 0:
            return []
        self.total_samples_received += int(pcm_f32.size)
        if self._tail_pcm.size:
            buf = np.concatenate((self._tail_pcm, pcm_f32))
        else:
            buf = pcm_f32

        n_frames = len(buf) // SILERO_FRAME
        self._tail_pcm = buf[n_frames * SILERO_FRAME :]
        messages: list[dict[str, Any]] = []

        for i in range(n_frames):
            frame = buf[i * SILERO_FRAME : (i + 1) * SILERO_FRAME]
            next_at_ms = (self.total_samples_vad + SILERO_FRAME) / 16.0

            # Causal ordering aligned with soulx_swift.rounds.decode_rounds:
            # any 160ms+40ms block whose block_avail_ms is strictly earlier than
            # this 32ms Silero frame's end (next_at_ms) must execute BEFORE accept_vad
            # advances stream.now_ms to next_at_ms (eliminates +0..31ms clock drift).
            appended_before = False
            if self.stream.segment_active:
                self._round_pcm = np.concatenate((self._round_pcm, frame))
                appended_before = True
                while self.stream.segment_active:
                    total_round_samples = self._round_pcm_offset + len(self._round_pcm)
                    needed = (self._block_cursor + 1) * BLOCK + AHEAD
                    if total_round_samples < needed:
                        break
                    block_avail_ms = self._round_start_ms + (self._block_cursor + 1) * 160 + 40
                    if block_avail_ms >= next_at_ms:
                        break
                    if (
                        self._fallback_deadline_ms is not None
                        and self._fallback_deadline_ms < block_avail_ms
                    ):
                        messages.extend(self._maybe_fire_fallback(block_avail_ms))
                        if not self.stream.segment_active:
                            break
                    messages.extend(self._push_one_block(self._block_cursor, block_avail_ms))
                    self._block_cursor += 1
                    self._trim_round_pcm()

            with torch.inference_mode():
                prob = float(self.vad(torch.from_numpy(frame), RATE).item())
            obs = self.gate.push(frame, prob)
            self.total_samples_vad += SILERO_FRAME
            at_ms = obs["frame_end_ms"]

            self._vad_history.append((at_ms, bool(obs["voiced"])))
            if len(self._vad_history) > 256:
                self._vad_history = self._vad_history[-128:]

            # Fire any fallback timer that strictly expired BEFORE this frame arrived
            if (
                self._fallback_deadline_ms is not None
                and self._fallback_deadline_ms < at_ms
            ):
                messages.extend(self._maybe_fire_fallback(at_ms))

            if obs["voiced"]:
                self._last_voiced_ms = float(at_ms)
                self._consec_silent_chunks = 0
                self._has_speech_in_round = True
                self._turn_emitted_since_speech = False
                self._backchannel_pause = False
                self._post_turn_reset_deadline_ms = None
                self._clear_fallback(emit_cancel_at=at_ms, reason="voiced")
                messages.extend(self._drain_transitions())
            else:
                messages.extend(self._maybe_fire_fallback(at_ms))
                messages.extend(self._maybe_auto_reset_kv(at_ms))

            if self.stream.segment_active or self.stream.posthoc:
                deadline = self.stream.deadline_ms
                if deadline is not None and deadline < at_ms:
                    confirmed = self.stream.advance(deadline)
                    messages.extend(self._drain_transitions())
                    messages.extend(self._format_confirmed(confirmed))

            was_active = self.stream.segment_active
            opened, confirmed = self.stream.accept_vad(
                obs,
                start_on_silero=(self.cfg.segment_mode != "continuous"),
                end_on_silence=(
                    self.cfg.segment_mode == "silero-rounds"
                    and self.cfg.round_end == "silero"
                ),
            )
            messages.extend(self._drain_transitions())
            messages.extend(self._format_confirmed(confirmed))

            round_ended = was_active and not self.stream.segment_active and opened is None

            if (
                self.cfg.emit_vad
                or obs["changed"]
                or obs["end"]
                or opened is not None
                or round_ended
            ):
                messages.append(
                    {
                        "type": "vad",
                        "session_id": self.session_id,
                        "frame_end_ms": round(at_ms, 2),
                        "prob": round(prob, 5),
                        "voiced": bool(obs["voiced"]),
                        "speech_resumed": bool(obs["speech_resumed"]),
                        "round_started_ms": round(opened, 2) if opened is not None else None,
                        "round_ended": bool(round_ended),
                        "round_end_reason": self.stream.end_reason if round_ended else None,
                        "round_index": self.stream.round_index,
                        "ts": time.time(),
                    }
                )

            if opened is not None:
                self._round_pcm = obs["pcm"].astype(np.float32, copy=True)
                self._round_pcm_offset = 0
                self._round_start_ms = float(opened)
                self._round_detected_ms = float(at_ms)
                self._block_cursor = 0
                self._consec_silent_chunks = 0
                self._round_infer_ms = []
            elif self.stream.segment_active and not appended_before:
                self._round_pcm = np.concatenate((self._round_pcm, frame))

            # Fire all complete blocks available up to this Silero frame (including exact ties & pre-roll)
            while self.stream.segment_active:
                total_round_samples = self._round_pcm_offset + len(self._round_pcm)
                needed = (self._block_cursor + 1) * BLOCK + AHEAD
                if total_round_samples < needed:
                    break
                block_avail_ms = self._round_start_ms + (self._block_cursor + 1) * 160 + 40
                messages.extend(self._push_one_block(self._block_cursor, block_avail_ms))
                self._block_cursor += 1
                self._trim_round_pcm()

        # Zero-jitter optimization: if a complete 160ms+40ms block is already ready
        # using the <32ms PCM tail, fire it immediately without waiting for the next 32ms Silero frame!
        if self.stream.segment_active and self._tail_pcm.size > 0:
            while self.stream.segment_active:
                total_with_tail = self._round_pcm_offset + len(self._round_pcm) + len(self._tail_pcm)
                needed = (self._block_cursor + 1) * BLOCK + AHEAD
                if total_with_tail < needed:
                    break
                block_avail_ms = self._round_start_ms + (self._block_cursor + 1) * 160 + 40
                messages.extend(
                    self._push_one_block(
                        self._block_cursor,
                        block_avail_ms,
                        extra_tail=self._tail_pcm,
                    )
                )
                self._block_cursor += 1
                self._trim_round_pcm()

        return messages

    def flush_eof(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        end_ms = self.total_samples_received / 16.0

        if self._tail_pcm.size > 0:
            if self.stream.segment_active:
                self._round_pcm = np.concatenate((self._round_pcm, self._tail_pcm))
            self._tail_pcm = np.zeros(0, dtype=np.float32)

        while self.stream.segment_active:
            total_round_samples = self._round_pcm_offset + len(self._round_pcm)
            if total_round_samples <= self._block_cursor * BLOCK:
                break
            block_avail_ms = min(
                self._round_start_ms + (self._block_cursor + 1) * 160 + 40,
                end_ms,
            )
            messages.extend(self._push_one_block(self._block_cursor, block_avail_ms))
            self._block_cursor += 1
            self._trim_round_pcm()

        if self.stream.segment_active or self.stream.posthoc:
            final_at = max(end_ms, self.stream.now_ms)
            deadline = self.stream.deadline_ms
            if deadline is not None and deadline <= final_at:
                confirmed = self.stream.advance(deadline)
                messages.extend(self._drain_transitions())
                messages.extend(self._format_confirmed(confirmed))
            confirmed = self.stream.advance(final_at)
            messages.extend(self._drain_transitions())
            messages.extend(self._format_confirmed(confirmed))
            messages.extend(self._maybe_fire_fallback(final_at))
            self._clear_fallback()
            self.stream.end_segment(reason="eof")
            messages.extend(self._drain_transitions())

        messages.append(
            {
                "type": "eof_ack",
                "session_id": self.session_id,
                "observed_until_ms": round(end_ms, 2),
                "ts": time.time(),
            }
        )
        return messages


def decode_pcm_bytes(raw: bytes, fmt: str) -> np.ndarray:
    if not raw:
        return np.zeros(0, dtype=np.float32)
    if fmt == "pcm16":
        usable = len(raw) - (len(raw) % 2)
        if usable == 0:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
    if fmt == "float32":
        usable = len(raw) - (len(raw) % 4)
        if usable == 0:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(raw[:usable], dtype="<f4").copy()
    raise ValueError(f"Unsupported audio format: {fmt}")


def build_app(
    shared: SharedModels,
    default_cfg: SessionConfig,
    worker_id: str,
    default_page: str = "docs",
) -> FastAPI:
    default_cfg = default_cfg.for_model(shared.state_model)
    with_intent = has_intent_head(shared.state_model)
    states = list(STATES[:4] if with_intent else STATES)

    def public_config(cfg: SessionConfig) -> dict[str, Any]:
        fields = asdict(cfg)
        if not with_intent:
            fields.pop("accept_intent_threshold")
            fields.pop("barge_in_threshold")
        else:
            fields["intent_version"] = shared.state_model.config.soulx_intent["version"]
            fields["accept_intent_threshold"], fields["barge_in_threshold"] = intent_thresholds(
                shared.state_model.config.soulx_intent, cfg.accept_intent_threshold, cfg.barge_in_threshold
            )
        return fields

    app = FastAPI(title=f"SoulX Streaming Semantic VAD Worker ({worker_id})")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    active_sessions: dict[str, StreamingSemanticVADSession] = {}

    @app.get("/", response_class=HTMLResponse)
    async def root_page():
        target = DEMO_HTML_PATH if default_page == "demo" else DOCS_HTML_PATH
        if not target.is_file():
            fallback = DOCS_HTML_PATH if target == DEMO_HTML_PATH else DEMO_HTML_PATH
            if fallback.is_file():
                target = fallback
            else:
                raise HTTPException(status_code=404, detail=f"{target.name} not found")
        return HTMLResponse(target.read_text(encoding="utf-8"))

    @app.get("/demo", response_class=HTMLResponse)
    async def web_demo_page():
        if not DEMO_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="web_demo.html not found")
        return HTMLResponse(DEMO_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api-docs", response_class=HTMLResponse)
    async def api_docs_page():
        if not DOCS_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="api_docs.html not found")
        return HTMLResponse(DOCS_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/demo-wavs")
    async def list_demo_wavs():
        items = []
        for name, path in DEMO_WAV_ALLOWLIST.items():
            if path.is_file():
                label = name.split("_")[0]
                items.append(
                    {
                        "name": name,
                        "label": label,
                        "size_bytes": path.stat().st_size,
                        "url": f"/api/demo-wavs/{name}",
                    }
                )
        return JSONResponse({"wavs": items})

    @app.get("/api/demo-wavs/{name}")
    async def get_demo_wav(name: str):
        path = DEMO_WAV_ALLOWLIST.get(name)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Demo WAV not found")
        return FileResponse(str(path), media_type="audio/wav", filename=name)

    @app.get("/health")
    async def health():
        npu_count = (
            int(torch.npu.device_count())
            if hasattr(torch, "npu") and torch.npu.is_available()
            else 0
        )
        return JSONResponse(
            {
                "status": "ok",
                "worker_id": worker_id,
                "encoder_device": shared.encoder_device,
                "decoder_device": shared.decoder_device,
                "encoder_dtype": shared.encoder_dtype_name,
                "dtype": shared.dtype_name,
                "whisper_graph": shared.whisper_graph_enabled,
                "qwen_graph_slots_total": shared._total_slots,
                "qwen_graph_slots_free": len(shared._free_slots),
                "max_cache_len": shared.max_cache_len,
                "npu_visible_count": npu_count,
                "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                "checkpoint": str(shared.checkpoint_dir),
                "glm_tokenizer": str(shared.glm_tokenizer_dir),
                "silero_jit": str(shared.silero_jit_path),
                "fsm_table": str(shared.fsm_table_path) if shared.fsm_table_path else None,
                "codebook_sha256": shared.codebook_sha256,
                "codebook_verified": shared.codebook_verified,
                "states": states,
                "default_config": public_config(default_cfg),
                "active_sessions": len(active_sessions),
            }
        )

    async def handle_ws(ws: WebSocket):
        await ws.accept()
        session_id = ws.query_params.get("session_id") or uuid.uuid4().hex[:12]
        try:
            cfg = SessionConfig.from_mapping(default_cfg, dict(ws.query_params)).for_model(shared.state_model)
        except Exception as exc:
            await ws.send_json({"type": "error", "message": str(exc)})
            await ws.close(code=1008)
            return

        session = StreamingSemanticVADSession(session_id, shared, cfg)
        active_sessions[session_id] = session
        logger.info(
            "WS connected [%s]: session=%s graph=%s",
            worker_id,
            session_id,
            session.graph_slot is not None,
        )

        await ws.send_json(
            {
                "type": "ready",
                "session_id": session_id,
                "worker_id": worker_id,
                "graph_mode": session.graph_slot is not None,
                "sample_rate": RATE,
                "states": states,
                "config": public_config(session.cfg),
            }
        )

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break

                if msg.get("bytes") is not None:
                    pcm = decode_pcm_bytes(msg["bytes"], session.cfg.format)
                    async with shared.infer_lock:
                        events = await asyncio.to_thread(session.process_pcm, pcm)
                    for ev in events:
                        await ws.send_json(ev)
                    continue

                text = msg.get("text")
                if text is None:
                    continue
                try:
                    data = json.loads(text)
                except json.JSONDecodeError as exc:
                    await ws.send_json({"type": "error", "message": f"Invalid JSON: {exc}"})
                    continue

                msg_type = data.get("type", "")
                if msg_type == "ping":
                    await ws.send_json({"type": "pong", "ts": time.time()})
                elif msg_type == "config":
                    try:
                        new_cfg = SessionConfig.from_mapping(session.cfg, data)
                        session.cfg = new_cfg.for_model(shared.state_model)
                        session.reset()
                        await ws.send_json(
                            {
                                "type": "config_ack",
                                "session_id": session_id,
                                "config": public_config(session.cfg),
                            }
                        )
                    except Exception as exc:
                        await ws.send_json({"type": "error", "message": str(exc)})
                elif msg_type == "reset":
                    session.reset()
                    await ws.send_json(
                        {"type": "reset_ack", "session_id": session_id, "ts": time.time()}
                    )
                elif msg_type == "audio":
                    fmt = data.get("format", session.cfg.format)
                    try:
                        raw = base64.b64decode(data["audio"])
                        pcm = decode_pcm_bytes(raw, fmt)
                    except Exception as exc:
                        await ws.send_json({"type": "error", "message": f"Bad audio payload: {exc}"})
                        continue
                    async with shared.infer_lock:
                        events = await asyncio.to_thread(session.process_pcm, pcm)
                    for ev in events:
                        await ws.send_json(ev)
                elif msg_type in ("eof", "flush"):
                    async with shared.infer_lock:
                        events = await asyncio.to_thread(session.flush_eof)
                    for ev in events:
                        await ws.send_json(ev)
                else:
                    await ws.send_json(
                        {"type": "error", "message": f"Unknown message type: {msg_type!r}"}
                    )
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.exception("WS error [%s] session %s: %s", worker_id, session_id, exc)
            try:
                await ws.send_json({"type": "error", "message": str(exc)})
            except Exception:
                pass
        finally:
            session.close()
            active_sessions.pop(session_id, None)
            logger.info("WS disconnected [%s]: session=%s", worker_id, session_id)

    app.add_api_websocket_route("/ws", handle_ws)
    app.add_api_websocket_route("/turn", handle_ws)
    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SoulX Streaming Semantic VAD Worker")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--worker-id", default="worker-0")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=WORKSPACE_ROOT / "models" / "checkpoint-1370",
    )
    p.add_argument(
        "--glm-tokenizer",
        type=Path,
        default=WORKSPACE_ROOT / "models" / "glm-4-voice-tokenizer",
    )
    p.add_argument(
        "--silero-jit",
        type=Path,
        default=WORKSPACE_ROOT / "models" / "silero_vad.jit",
    )
    p.add_argument(
        "--fsm-table",
        type=Path,
        default=DEFAULT_FSM_TABLE if DEFAULT_FSM_TABLE.is_file() else None,
        help="Path to 5-class FSM transition JSON (ignored in argmax mode).",
    )
    p.add_argument("--no-fsm-table", action="store_true", help="Disable external FSM table.")
    p.add_argument("--device", default="auto")
    p.add_argument("--encoder-device", default=None)
    p.add_argument("--decoder-device", default=None)
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--encoder-dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--no-npu-graph", action="store_true")
    p.add_argument("--graph-slots", type=int, default=4)
    p.add_argument("--max-cache-len", type=int, default=1024)
    p.add_argument("--segment-mode", default="silero-rounds")
    p.add_argument("--round-end", choices=["silero", "explicit"], default="explicit")
    p.add_argument("--complete-bias", type=float, default=0.0)
    p.add_argument(
        "--accept-intent-threshold", type=float,
        help="Intent required to acquire on complete. V2 always accepts a held turn and shares a lone threshold across states.",
    )
    p.add_argument(
        "--barge-in-threshold", type=float,
        help="V2 acquires once on nonidle, incomplete or complete. V1 scores from the second nonidle. Both thresholds default off.",
    )
    p.add_argument("--hold-ms", type=int, default=120)
    p.add_argument("--finalize-mode", choices=["argmax", "raw", "allowed"], default="argmax")
    p.add_argument("--hold-scope", choices=["round", "posthoc"], default="posthoc")
    p.add_argument("--cancel-feedback", default=None)
    p.add_argument("--speaking-source", choices=["vad", "segment"], default="vad")
    p.add_argument(
        "--cancel-while-voiced",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cancel pending hold while Silero reports voiced (default: True).",
    )
    p.add_argument(
        "--incomplete-timeout-max-ms",
        type=int,
        default=1500,
        help="Max silence timeout (ms) when score=0 (0 = disabled, default: 1500).",
    )
    p.add_argument(
        "--incomplete-timeout-min-ms",
        type=int,
        default=440,
        help="Min silence timeout (ms) when score>=pref (40+160+240=440, default: 440).",
    )
    p.add_argument(
        "--incomplete-timeout-pref",
        type=float,
        default=0.55,
        help="Reference complete score mapped to incomplete_timeout_min_ms (default: 0.55).",
    )
    p.add_argument(
        "--incomplete-timeout-gamma",
        type=float,
        default=1.5,
        help="Nonlinear exponent gamma for adaptive timeout curve (1.0 = linear, default: 1.5).",
    )
    p.add_argument(
        "--incomplete-timeout-exclude-nonidle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude nonidle prob via p_complete/(1-p_nonidle) for adaptive timeout (default: True).",
    )
    p.add_argument(
        "--max-silent-nonidle-chunks",
        type=int,
        default=1,
        help="Max consecutive wholly-silent 160ms chunks allowed to stay nonidle before enforcing FSM silent transitions (-1 = disabled, default: 1).",
    )
    p.add_argument(
        "--silent-complete-min-prob",
        type=float,
        default=0.05,
        help="Minimum raw p_complete required to choose complete over incomplete when nonidle is suppressed on silent chunk >= 2 (default: 0.05).",
    )
    p.add_argument(
        "--post-turn-reset-silence-ms",
        type=int,
        default=800,
        help="Auto-reset KV cache after this silence (ms) following semantic turn_complete (0 = disabled, default: 800).",
    )
    p.add_argument(
        "--idle-reset-silence-ms",
        type=int,
        default=4000,
        help="Auto-reset KV cache after prolonged idle/backchannel silence (ms) without turn_complete (0 = disabled, default: 4000).",
    )
    p.add_argument("--default-page", choices=["docs", "demo"], default="docs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    default_device = resolve_device(args.device)
    enc_dev = resolve_device(args.encoder_device) if args.encoder_device else default_device
    dec_dev = resolve_device(args.decoder_device) if args.decoder_device else default_device
    fsm_table = (
        None
        if (args.no_fsm_table or args.finalize_mode == "argmax")
        else args.fsm_table
    )

    shared = SharedModels(
        checkpoint_dir=args.checkpoint,
        glm_tokenizer_dir=args.glm_tokenizer,
        silero_jit_path=args.silero_jit,
        encoder_device=enc_dev,
        decoder_device=dec_dev,
        dtype_name=args.dtype,
        encoder_dtype_name=args.encoder_dtype,
        fsm_table_path=fsm_table,
        use_npu_graph=not args.no_npu_graph,
        graph_slots=args.graph_slots,
        max_cache_len=args.max_cache_len,
    )
    default_cfg = SessionConfig(
        segment_mode=args.segment_mode,
        round_end=args.round_end,
        complete_bias=args.complete_bias,
        accept_intent_threshold=args.accept_intent_threshold,
        barge_in_threshold=args.barge_in_threshold,
        hold_ms=args.hold_ms,
        finalize_mode=args.finalize_mode,
        hold_scope=args.hold_scope,
        cancel_feedback=args.cancel_feedback,
        speaking_source=args.speaking_source,
        cancel_while_voiced=bool(args.cancel_while_voiced),
        incomplete_timeout_max_ms=args.incomplete_timeout_max_ms,
        incomplete_timeout_min_ms=args.incomplete_timeout_min_ms,
        incomplete_timeout_pref=args.incomplete_timeout_pref,
        incomplete_timeout_gamma=args.incomplete_timeout_gamma,
        incomplete_timeout_exclude_nonidle=bool(args.incomplete_timeout_exclude_nonidle),
        max_silent_nonidle_chunks=args.max_silent_nonidle_chunks,
        silent_complete_min_prob=args.silent_complete_min_prob,
        post_turn_reset_silence_ms=args.post_turn_reset_silence_ms,
        idle_reset_silence_ms=args.idle_reset_silence_ms,
    )
    app = build_app(shared, default_cfg, args.worker_id, default_page=args.default_page)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
