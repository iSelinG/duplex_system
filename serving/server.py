"""HTTP/WebSocket serving for the five-state woASR turn detector.

This turns the batch entry point in ``soulx_swift.infer_wav`` into a long-lived
service.  The WhisperVQ encoder and the five-class checkpoint are loaded once;
every request gets its own KV cache and post-processing state.

Endpoints
---------
``POST /v1/turn``
    ``multipart/form-data`` with field ``audio``: 16 kHz mono PCM16 WAV.
    Returns per-160 ms states, five-class probabilities and the
    candidate/confirm/cancel event stream.

``WS /v1/stream``
    Binary 16 kHz mono PCM16 chunks in, JSON block/event messages out.
    Send ``{"type": "end"}`` to append trailing silence, flush pending
    candidates and close the session.

Run::

    cd /data/s00930307/2012_training/soulx-woasr-swift-main_v6
    CUDA_VISIBLE_DEVICES=0 python serving/server.py \
        --model /path/to/checkpoint-27759 \
        --bias 1.25 --hold-ms 240 --dtype bfloat16

The process keeps exactly one model instance.  Do not start multiple uvicorn
workers on one GPU; put one process per GPU behind a load balancer instead.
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
import threading
import time
import uuid
import wave
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketDisconnect

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from soulx_swift.data import STATES  # noqa: E402
from runtime.encode_glm import AHEAD, BLOCK, RATE, block_window  # noqa: E402
from runtime.infer_wav import (  # noqa: E402
    DEFAULT_GLM_TOKENIZER,
    DEFAULT_SPEECH_TOKENIZER_ROOT,
    load_encoder,
)
from soulx_swift.model import NativeBlockDecoder, SoulXQwen3ForStatePrediction  # noqa: E402
from runtime.policy.config import (  # noqa: E402
    PRESETS,
    describe,
    fingerprint,
    load_policy,
    validate_policy,
)
from runtime.policy.catalog import catalog, validate_serving_policy  # noqa: E402
from runtime.turns import StateStream  # noqa: E402
from serving.protocol import decision_event, decision_state  # noqa: E402
from serving.batch_runs import RunManager  # noqa: E402

BLOCK_MS = BLOCK * 1000.0 / RATE
LOOKAHEAD_MS = AHEAD * 1000.0 / RATE
DEFAULT_MODEL = "/data/s00930307/2012_training/output/light_v1_main5class_1ep/checkpoint-27759"
WEB_DIR = Path(__file__).resolve().parent / "web"
COMPAT_STATE_MAP = {
    "complete": "speak",
    "incomplete": "wait",
    "idle": "idle",
    "nonidle": "nonidle",
    "backchannel": "backchannel",
}

logger = logging.getLogger("soulx_turn_api")


class BadAudio(ValueError):
    """The uploaded or streamed audio does not satisfy the API contract."""


class LimitExceeded(ValueError):
    """The request exceeds a configured size or duration limit."""


def effective_trailing_ms(trailing_ms: float, hold_ms: int) -> float:
    """Silence appended at end-of-stream.

    A positive hold needs at least one more block after the candidate deadline,
    otherwise ``end_segment(reason="eof")`` drops the pending candidate.
    """
    needed = float(hold_ms) + BLOCK_MS if hold_ms > 0 else 0.0
    return max(float(trailing_ms), needed)


def pcm16_from_bytes(raw: bytes) -> np.ndarray:
    if len(raw) % 2:
        raise BadAudio("PCM16 payload must have an even byte length")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            frames = wav.getnframes()
            if (channels, width, rate) != (1, 2, RATE):
                raise BadAudio(
                    "expected 16 kHz mono PCM16 WAV, got "
                    f"channels={channels} width={width * 8}bit rate={rate}"
                )
            raw = wav.readframes(frames)
    except (wave.Error, EOFError) as exc:
        raise BadAudio(f"invalid WAV: {exc}") from exc
    if frames <= 0 or len(raw) != frames * 2:
        raise BadAudio("empty or truncated WAV")
    return pcm16_from_bytes(raw), frames


def summarize_states(
    states: list[dict[str, Any]], turns: list[dict[str, Any]]
) -> dict[str, Any]:
    state_counts = {name: 0 for name in STATES}
    for state in states:
        name = state.get("state")
        if name in state_counts:
            state_counts[name] += 1
    turn_counts = {"complete": 0, "cancelled": 0, "dropped": 0}
    for turn in turns:
        name = turn.get("state")
        if name in turn_counts:
            turn_counts[name] += 1
    confirms = [turn for turn in turns if turn.get("state") == "complete"]
    first = confirms[0] if confirms else None
    return {
        "state_count": len(states),
        "state_counts": state_counts,
        "turn_counts": turn_counts,
        "first_candidate_ms": first.get("candidate_ms") if first else None,
        "first_confirm_ms": first.get("confirmed_ms") if first else None,
        "first_confirm_frame_end_ms": first.get("frame_end_ms") if first else None,
        "final_state": states[-1]["state"] if states else "idle",
    }


@dataclass
class ServerConfig:
    model: str
    glm_tokenizer: Path
    speech_tokenizer_root: Optional[Path]
    device: str
    dtype: str
    trailing_ms: float
    max_audio_sec: float
    batch_size: int
    max_sessions: int
    allow_origins: list[str]
    preset: Optional[str]
    turn_config: Optional[str]
    policy_store: Optional[Path]
    policy: dict[str, Any]
    data_root: Path = Path(".")
    results_root: Path = Path("runs")


class Engine:
    """Shared encoder/model plus per-request decoder/event-stream factories."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        validate_serving_policy(cfg.policy)
        self.lock = threading.Lock()
        self.policy_lock = threading.Lock()
        self.policy_revision = 0
        self.dtype = None if cfg.dtype == "auto" else getattr(torch, cfg.dtype)
        torch.set_grad_enabled(False)

        started = time.perf_counter()
        self.encoder, self.encoder_source = load_encoder(
            cfg.glm_tokenizer, cfg.speech_tokenizer_root, cfg.device
        )
        self.model = (
            SoulXQwen3ForStatePrediction.from_pretrained(cfg.model, dtype=self.dtype)
            .to(cfg.device)
            .eval()
        )
        layout = self.model.config.soulx_layout
        if tuple(layout["states"]) != STATES:
            raise ValueError(f"unexpected state order in checkpoint: {layout['states']}")
        self.audio_table = torch.tensor(
            layout["audio_token_ids"], device=cfg.device, dtype=torch.long
        )
        self.policy = cfg.policy
        self.hold_ms = int(cfg.policy["runtime"]["events"]["hold_ms"])
        self.load_seconds = time.perf_counter() - started
        self._warmup()
        logger.info(
            "loaded model=%s encoder=%s device=%s dtype=%s in %.2fs",
            cfg.model,
            self.encoder_source,
            cfg.device,
            cfg.dtype,
            self.load_seconds,
        )

    def new_decoder(self) -> NativeBlockDecoder:
        # complete_bias remains 0 here: the value lives in the policy and is
        # applied by policy.core, exactly as eval_easyturn does.
        return NativeBlockDecoder(self.model, policy=self.policy)

    def new_stream(self, on_event, policy=None) -> tuple[NativeBlockDecoder, StateStream]:
        if policy is None:
            with self.policy_lock:
                policy = deepcopy(self.policy)
        else:
            policy = deepcopy(policy)
        hold_ms = int(policy["runtime"]["events"]["hold_ms"])
        decoder = NativeBlockDecoder(self.model, policy=policy)
        stream = StateStream(
            hold_ms,
            decoder=decoder,
            speaking_source="segment",
            policy=policy,
            on_transition=on_event,
        )
        return decoder, stream

    def update_policy(self, policy: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Validate, persist, then publish a new policy for new requests."""
        validate_policy(policy)
        validate_serving_policy(policy)
        store = self.cfg.policy_store
        if store is not None:
            store.parent.mkdir(parents=True, exist_ok=True)
            tmp = store.with_name(store.name + ".tmp")
            tmp.write_text(
                json.dumps(policy, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp.replace(store)
        with self.policy_lock:
            self.policy = deepcopy(policy)
            self.hold_ms = int(policy["runtime"]["events"]["hold_ms"])
            self.policy_revision += 1
            return deepcopy(self.policy), self.policy_revision

    def _ids(self, pair: list[int]) -> torch.Tensor:
        code_ids = torch.tensor(pair, device=self.cfg.device, dtype=torch.long)
        return self.audio_table[code_ids][None]

    def encode_pcm(self, pcm: np.ndarray) -> list[list[int]]:
        pairs: list[list[int]] = []
        step = max(1, self.cfg.batch_size) * BLOCK
        for start in range(0, len(pcm), step):
            windows = [
                block_window(pcm, pos)
                for pos in range(start, min(len(pcm), start + step), BLOCK)
            ]
            with self.lock:
                codes = self.encoder(windows)
            if len(codes) != len(windows) or any(len(pair) != 2 for pair in codes):
                raise RuntimeError("encoder returned an invalid block batch")
            pairs.extend([int(code) for code in pair] for pair in codes)
        return pairs

    def encode_window(self, window: np.ndarray) -> list[int]:
        codes = self.encoder([window])
        if len(codes) != 1 or len(codes[0]) != 2:
            raise RuntimeError("encoder returned an invalid block")
        return [int(code) for code in codes[0]]

    def _push_pair_locked(
        self,
        stream: StateStream,
        pair: list[int],
        block_index: int,
        available_ms: float,
        rms: Optional[float] = None,
    ) -> dict[str, Any]:
        audio_ids = self._ids(pair)
        state, raw, reported, _ = stream.push(audio_ids, available_ms, speaking=True, rms=rms)
        notices = stream.pop_notices()
        if raw is None:
            model_state_name = "idle"
            state_name = "idle"
            reported_name = "idle"
            probabilities: dict[str, float] = {}
            confidence = 0.0
        else:
            probabilities = {
                name: round(float(prob), 6)
                for name, prob in zip(STATES, raw.float().softmax(-1)[0].tolist())
            }
            model_state_name = STATES[int(raw.argmax(-1)[0])]
            state_name = STATES[int(state)] if state is not None else "idle"
            reported_name = STATES[int(reported)] if reported is not None else "idle"
            # Incomplete 等待策略的 speak 是强制端点；对外五态须同步为 complete。
            # timeout 模式只保留 wait_timeout notice，不伪造 complete。
            if any(notice.get("kind") == "speak" for notice in notices):
                reported_name = "complete"
            confidence = round(max(probabilities.values()), 6) if probabilities else 0.0
        frame_start = float(block_index) * BLOCK_MS
        record = {
            "block": block_index,
            "frame_start_ms": round(frame_start, 3),
            "frame_end_ms": round(frame_start + BLOCK_MS, 3),
            "decision_ms": round(float(available_ms), 3),
            "model_state": model_state_name,
            "state": state_name,
            "reported": reported_name,
            "confidence": confidence,
            "probabilities": probabilities,
            "corrections": (
                list(stream.decoder._last_decision.overrides[0])
                if raw is not None and getattr(stream.decoder, "_last_decision", None) is not None
                else []
            ),
        }
        if notices:
            record["notices"] = notices
        return record

    def push_pair(
        self,
        stream: StateStream,
        pair: list[int],
        block_index: int,
        available_ms: float,
        rms: Optional[float] = None,
    ) -> dict[str, Any]:
        with self.lock:
            return self._push_pair_locked(stream, pair, block_index, available_ms, rms)

    def encode_and_push(
        self,
        stream: StateStream,
        window: np.ndarray,
        block_index: int,
        available_ms: float,
        rms: Optional[float] = None,
    ) -> dict[str, Any]:
        """One streaming step: encode one 160 ms block and run the model under one lock."""
        with self.lock:
            pair = self.encode_window(window)
            return self._push_pair_locked(stream, pair, block_index, available_ms, rms)

    def _warmup(self) -> None:
        pcm = np.zeros(BLOCK * 3, dtype=np.float32)
        end_ms = len(pcm) * 1000.0 / RATE
        pairs = self.encode_pcm(pcm)
        _, stream = self.new_stream(lambda _event: None)
        stream.start_segment(0)
        for index, pair in enumerate(pairs):
            self.push_pair(
                stream,
                pair,
                index,
                min((index + 1) * BLOCK_MS + LOOKAHEAD_MS, end_ms),
            )
        with self.lock:
            stream.advance(end_ms)
            stream.end_segment(reason="warmup")

    def _prepare_wav(
        self, data: bytes, *, hold_ms: Optional[int] = None
    ) -> tuple[np.ndarray, int, float, float, float, list[list[int]]]:
        pcm, source_frames = decode_wav_bytes(data)
        source_ms = source_frames * 1000.0 / RATE
        if source_ms > self.cfg.max_audio_sec * 1000.0 + 1e-9:
            raise LimitExceeded(
                f"audio is {source_ms / 1000:.2f}s; limit is {self.cfg.max_audio_sec:.2f}s"
            )

        tail_ms = effective_trailing_ms(
            self.cfg.trailing_ms, self.hold_ms if hold_ms is None else hold_ms
        )
        tail = np.zeros(int(round(tail_ms * RATE / 1000.0)), dtype=np.float32)
        if len(tail):
            pcm = np.concatenate([pcm, tail])
        end_ms = len(pcm) * 1000.0 / RATE

        pairs = self.encode_pcm(pcm)
        if not pairs:
            raise BadAudio("no complete 160 ms block in the recording")
        return pcm, source_frames, source_ms, tail_ms, end_ms, pairs

    def run_wav_bytes(self, data: bytes, request_id: str, *, policy=None) -> dict[str, Any]:
        started = time.perf_counter()
        if policy is None:
            with self.policy_lock:
                policy = deepcopy(self.policy)
        hold_ms = int(policy["runtime"]["events"]["hold_ms"])
        pcm, _, source_ms, tail_ms, end_ms, pairs = self._prepare_wav(data, hold_ms=hold_ms)

        events: list[dict[str, Any]] = []
        _, stream = self.new_stream(events.append, policy)
        stream.start_segment(0)
        tracker = TurnTracker()
        cursor = 0
        states: list[dict[str, Any]] = []
        for index, pair in enumerate(pairs):
            record = self.push_pair(
                stream,
                pair,
                index,
                min((index + 1) * BLOCK_MS + LOOKAHEAD_MS, end_ms),
                float(np.sqrt(np.mean(np.square(pcm[index * BLOCK:(index + 1) * BLOCK])))),
            )
            states.append(record)
            tracker.consume(events[cursor:])
            cursor = len(events)
        with self.lock:
            stream.advance(end_ms)
            stream.end_segment(reason="eof")
            final_notices = stream.pop_notices()
        tracker.consume(events[cursor:])

        return {
            "request_id": request_id,
            "model": self.cfg.model,
            "encoder_source": self.encoder_source,
            "audio_ms": round(source_ms, 3),
            "observed_until_ms": round(end_ms, 3),
            "trailing_ms": round(tail_ms, 3),
            "config": {
                "bias": float(policy["runtime"]["score"]["complete_bias"]["value"]),
                "hold_ms": hold_ms,
                "preset": self.cfg.preset,
                "policy": describe(policy),
                "policy_fingerprint": fingerprint(policy),
            },
            "states": states,
            "turns": tracker.turns,
            "notices": final_notices,
            "summary": summarize_states(states, tracker.turns),
            "processing_ms": round((time.perf_counter() - started) * 1000.0, 1),
        }

    def run_wav_stream(self, data: bytes, request_id: str, emit) -> None:
        """Decode one WAV and stream a state timeline, one 160 ms frame at a time.

        Output messages are ``state`` (the primary evaluation output),
        ``turn`` (candidate+confirm collapsed into one record) and ``done``.
        Candidate/confirm are not emitted as separate lines.
        """
        started = time.perf_counter()
        pcm, _, source_ms, tail_ms, end_ms, pairs = self._prepare_wav(data)
        emit(
            {
                "type": "processing",
                "request_id": request_id,
                "audio_ms": round(source_ms, 3),
                "observed_until_ms": round(end_ms, 3),
                "states": len(pairs),
            }
        )

        events: list[dict[str, Any]] = []
        _, stream = self.new_stream(events.append)
        stream.start_segment(0)
        tracker = TurnTracker()
        cursor = 0
        states: list[dict[str, Any]] = []
        for index, pair in enumerate(pairs):
            record = self.push_pair(
                stream,
                pair,
                index,
                min((index + 1) * BLOCK_MS + LOOKAHEAD_MS, end_ms),
                float(np.sqrt(np.mean(np.square(pcm[index * BLOCK:(index + 1) * BLOCK])))),
            )
            states.append(record)
            for turn in tracker.consume(events[cursor:]):
                emit({"type": "turn", **turn})
            cursor = len(events)
            emit({"type": "state", **record})

        with self.lock:
            stream.advance(end_ms)
            stream.end_segment(reason="eof")
            final_notices = stream.pop_notices()
        for turn in tracker.consume(events[cursor:]):
            emit({"type": "turn", **turn})

        emit(
            {
                "type": "done",
                "request_id": request_id,
                "audio_ms": round(source_ms, 3),
                "observed_until_ms": round(end_ms, 3),
                "trailing_ms": round(tail_ms, 3),
                "states_received": len(states),
                "notices": final_notices,
                "summary": summarize_states(states, tracker.turns),
                "processing_ms": round((time.perf_counter() - started) * 1000.0, 1),
            }
        )


class StreamSession:
    """One WebSocket session: its own KV cache, event stream and audio buffer."""

    def __init__(self, engine: Engine, request_id: str):
        self.engine = engine
        self.request_id = request_id
        self.events: list[dict[str, Any]] = []
        with engine.policy_lock:
            self.policy_revision = engine.policy_revision
            self.policy_fingerprint = fingerprint(engine.policy)
            self.policy_snapshot = deepcopy(engine.policy)
        _, self.stream = engine.new_stream(self.events.append, self.policy_snapshot)
        self.stream.start_segment(0)
        self.buffer = np.zeros(0, dtype=np.float32)
        self.next_block = 0
        self.states: list[dict[str, Any]] = []
        self.tracker = TurnTracker()
        self.source_samples = 0
        self.finished = False

    def _push(self, index: int, cap: Optional[float]) -> dict[str, Any]:
        window = block_window(self.buffer, index * BLOCK)
        current = self.buffer[index * BLOCK:(index + 1) * BLOCK]
        rms = float(np.sqrt(np.mean(np.square(current)))) if len(current) else 0.0
        available = (index + 1) * BLOCK_MS + LOOKAHEAD_MS
        if cap is not None:
            available = min(available, cap)
        started = time.perf_counter()
        record = self.engine.encode_and_push(self.stream, window, index, available, rms)
        record["server_inference_ms"] = round(
            (time.perf_counter() - started) * 1000.0, 2
        )
        self.states.append(record)
        return record

    def feed(self, pcm: np.ndarray) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
        if self.finished:
            raise RuntimeError("stream already finished")
        if pcm.size:
            self.buffer = np.concatenate([self.buffer, pcm])
            self.source_samples += int(pcm.size)
        limit = int(self.engine.cfg.max_audio_sec * RATE)
        if self.source_samples > limit:
            raise LimitExceeded(
                f"stream exceeds {self.engine.cfg.max_audio_sec:.2f}s limit"
            )

        out: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        while (self.next_block + 1) * BLOCK + AHEAD <= len(self.buffer):
            before = len(self.events)
            record = self._push(self.next_block, cap=None)
            out.append((record, self.tracker.consume(self.events[before:])))
            self.next_block += 1
        return out

    def finish(
        self,
        *,
        append_tail: bool = True,
    ) -> tuple[
        list[tuple[dict[str, Any], list[dict[str, Any]]]],
        list[dict[str, Any]],
        dict[str, Any],
    ]:
        if self.finished:
            raise RuntimeError("stream already finished")
        self.finished = True
        if self.source_samples <= 0:
            raise BadAudio("no audio received before end")

        tail_ms = (
            effective_trailing_ms(self.engine.cfg.trailing_ms, self.engine.hold_ms)
            if append_tail
            else 0.0
        )
        tail = np.zeros(int(round(tail_ms * RATE / 1000.0)), dtype=np.float32)
        if len(tail):
            self.buffer = np.concatenate([self.buffer, tail])
        end_ms = len(self.buffer) * 1000.0 / RATE

        out: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        while self.next_block * BLOCK < len(self.buffer):
            before = len(self.events)
            record = self._push(self.next_block, cap=end_ms)
            out.append((record, self.tracker.consume(self.events[before:])))
            self.next_block += 1

        before = len(self.events)
        with self.engine.lock:
            self.stream.advance(end_ms)
            self.stream.end_segment(reason="eof")
            final_notices = self.stream.pop_notices()
        final_turns = self.tracker.consume(self.events[before:])

        return out, final_turns, {
            "audio_ms": round(self.source_samples * 1000.0 / RATE, 3),
            "observed_until_ms": round(end_ms, 3),
            "trailing_ms": round(tail_ms, 3),
            "states_received": len(self.states),
            "notices": final_notices,
            "summary": summarize_states(self.states, self.tracker.turns),
        }


class SessionLimiter:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.active = 0

    def try_acquire(self) -> bool:
        if self.active >= self.capacity:
            return False
        self.active += 1
        return True

    def release(self) -> None:
        self.active = max(0, self.active - 1)


class TurnTracker:
    """Collapse candidate/confirm/cancel/drop into one human-readable turn record.

    The raw event stream has two stages (candidate then confirm) because of the
    hold window.  For evaluation we expose one ``turn`` per decision instead of
    two unexplained lines.
    """

    def __init__(self) -> None:
        self.pending: dict[Optional[int], dict[str, Any]] = {}
        self.turns: list[dict[str, Any]] = []

    @staticmethod
    def _frame(index: Optional[int]) -> tuple[Optional[float], Optional[float]]:
        if index is None:
            return None, None
        return round(index * BLOCK_MS, 3), round((index + 1) * BLOCK_MS, 3)

    def consume(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for event in events:
            kind = event.get("kind")
            index = event.get("block_index")
            if kind == "candidate":
                self.pending[index] = event
                continue
            if kind not in ("confirm", "cancel", "drop"):
                continue
            candidate = self.pending.pop(index, None)
            base = candidate or event
            frame_start, frame_end = self._frame(index)
            at_ms = base.get("at_ms", base.get("available_ms"))
            deadline = event.get("deadline_ms")
            emitted = event.get("confirmed_ms", event.get("at_ms"))
            if kind == "confirm":
                turn = {
                    "state": "complete",
                    "block": index,
                    "frame_start_ms": frame_start,
                    "frame_end_ms": frame_end,
                    "candidate_ms": round(float(at_ms), 3) if at_ms is not None else None,
                    "deadline_ms": round(float(deadline), 3)
                    if deadline is not None
                    else None,
                    # Logical decision time: the confirmation deadline.
                    # ``emitted_ms`` keeps the actual block-boundary emission.
                    "confirmed_ms": round(
                        float(deadline if deadline is not None else emitted), 3
                    )
                    if (deadline is not None or emitted is not None)
                    else None,
                    "emitted_ms": round(float(emitted), 3)
                    if emitted is not None
                    else None,
                }
            elif kind == "cancel":
                turn = {
                    "state": "cancelled",
                    "block": index,
                    "frame_start_ms": frame_start,
                    "frame_end_ms": frame_end,
                    "candidate_ms": round(float(at_ms), 3) if at_ms is not None else None,
                    "deadline_ms": round(float(deadline), 3)
                    if deadline is not None
                    else None,
                    "cancelled_ms": round(float(event.get("at_ms")), 3)
                    if event.get("at_ms") is not None
                    else None,
                }
            else:
                turn = {
                    "state": "dropped",
                    "block": index,
                    "frame_start_ms": frame_start,
                    "frame_end_ms": frame_end,
                    "candidate_ms": round(float(at_ms), 3) if at_ms is not None else None,
                    "deadline_ms": round(float(deadline), 3)
                    if deadline is not None
                    else None,
                    "dropped_ms": round(float(event.get("at_ms")), 3)
                    if event.get("at_ms") is not None
                    else None,
                    "reason": event.get("reason"),
                }
            self.turns.append(turn)
            out.append(turn)
        return out


class TurnResponse(BaseModel):
    request_id: str
    statistics_run_id: Optional[str] = None
    model: str
    encoder_source: str
    audio_ms: float
    observed_until_ms: float
    trailing_ms: float
    config: dict[str, Any]
    states: list[dict[str, Any]]
    turns: list[dict[str, Any]]
    notices: list[dict[str, Any]]
    summary: dict[str, Any]
    processing_ms: float


async def safe_send_json(websocket: WebSocket, payload: dict[str, Any]) -> None:
    try:
        await websocket.send_json(payload)
    except Exception:
        pass


async def safe_close(websocket: WebSocket, code: int) -> None:
    try:
        await websocket.close(code=code)
    except Exception:
        pass


def create_app(cfg: ServerConfig) -> FastAPI:
    engine = Engine(cfg)
    runs = RunManager(engine, cfg.data_root, cfg.results_root)
    app = FastAPI(
        title="SoulX woASR Turn API",
        version="1.0.0",
        description=(
            "Five-state (idle/nonidle/complete/incomplete/backchannel) turn "
            "detection over 16 kHz mono PCM16 audio.  This is an endpointing "
            "signal, not an ASR transcript."
        ),
    )
    app.state.engine = engine
    app.state.runs = runs
    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    if cfg.allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.allow_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    limiter = SessionLimiter(cfg.max_sessions)

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/config" if WEB_DIR.is_dir() else "/docs")

    if WEB_DIR.is_dir():

        @app.get("/demo", include_in_schema=False)
        async def demo():
            return FileResponse(WEB_DIR / "index.html")

        @app.get("/config", include_in_schema=False)
        async def config_page():
            return FileResponse(WEB_DIR / "config.html")

    def stream_ready(protocol: str, request_id: str) -> dict[str, Any]:
        return {
            "type": "ready",
            "protocol": protocol,
            "request_id": request_id,
            "sample_rate": RATE,
            "block_ms": BLOCK_MS,
            "lookahead_ms": LOOKAHEAD_MS,
            "trailing_ms": effective_trailing_ms(cfg.trailing_ms, engine.hold_ms),
            "states": list(STATES),
            "limits": {"max_audio_sec": cfg.max_audio_sec},
            "config": {
                "bias": float(engine.policy["runtime"]["score"]["complete_bias"]["value"]),
                "hold_ms": engine.hold_ms,
                "preset": cfg.preset,
                "policy": describe(engine.policy),
                "policy_fingerprint": fingerprint(engine.policy),
                "policy_revision": engine.policy_revision,
                "policy_store": str(cfg.policy_store) if cfg.policy_store else None,
            },
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        return {
            "status": "ready",
            "model_loaded": True,
            "device": cfg.device,
            "dtype": cfg.dtype,
            "states": list(STATES),
            "block_ms": BLOCK_MS,
            "lookahead_ms": LOOKAHEAD_MS,
        }

    @app.get("/v1/config")
    async def get_config() -> dict[str, Any]:
        return {
            "model": cfg.model,
            "encoder_source": engine.encoder_source,
            "device": cfg.device,
            "dtype": cfg.dtype,
            "trailing_ms": effective_trailing_ms(cfg.trailing_ms, engine.hold_ms),
            "limits": {
                "max_audio_sec": cfg.max_audio_sec,
                "max_sessions": cfg.max_sessions,
            },
            "config": {
                "bias": float(engine.policy["runtime"]["score"]["complete_bias"]["value"]),
                "hold_ms": engine.hold_ms,
                "preset": cfg.preset,
                "policy": describe(engine.policy),
                "policy_fingerprint": fingerprint(engine.policy),
                "policy_revision": engine.policy_revision,
                "policy_store": str(cfg.policy_store) if cfg.policy_store else None,
            },
        }

    @app.get("/v1/policy")
    async def get_policy() -> dict[str, Any]:
        with engine.policy_lock:
            policy = deepcopy(engine.policy)
            revision = engine.policy_revision
        return {
            "policy": policy,
            "hold_ms": int(policy["runtime"]["events"]["hold_ms"]),
            "revision": revision,
            "store": str(cfg.policy_store) if cfg.policy_store else None,
        }

    @app.get("/v1/policy/catalog")
    async def get_policy_catalog() -> dict[str, Any]:
        return catalog()

    @app.get("/v1/runs")
    async def list_runs() -> dict[str, Any]:
        return {"data_root": str(runs.data_root), "results_root": str(runs.results_root), "runs": runs.list_runs()}

    @app.get("/v1/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        try:
            return runs.get_run(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/runs")
    async def start_run(request: Request) -> dict[str, Any]:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="manifest or audio_folder is required")
        try:
            return runs.start(payload.get("manifest") or None, payload.get("sample_id") or None,
                              payload.get("run_id") or None, payload.get("audio_folder") or None)
        except (ValueError, FileExistsError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/v1/policy")
    async def put_policy(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid JSON body") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="policy must be a JSON object")
        try:
            policy, revision = await run_in_threadpool(engine.update_policy, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("policy update failed")
            raise HTTPException(status_code=500, detail="policy update failed") from exc
        return {
            "policy": policy,
            "hold_ms": int(policy["runtime"]["events"]["hold_ms"]),
            "revision": revision,
            "store": str(cfg.policy_store) if cfg.policy_store else None,
        }

    @app.post("/v1/turn", response_model=TurnResponse)
    async def turn(
        response: Response,
        audio: UploadFile = File(...),
    ) -> dict[str, Any]:
        request_id = uuid.uuid4().hex
        max_bytes = int(cfg.max_audio_sec * RATE * 2) + 1024 * 1024
        if audio.size is not None and audio.size > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"audio exceeds {cfg.max_audio_sec:.0f}s limit",
            )
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty upload")
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"audio exceeds {cfg.max_audio_sec:.0f}s limit",
            )
        with engine.policy_lock:
            run_policy = deepcopy(engine.policy)
            run_revision = engine.policy_revision
        try:
            result = await run_in_threadpool(engine.run_wav_bytes, data, request_id, policy=run_policy)
            result["statistics_run_id"] = await run_in_threadpool(
                runs.record_single, request_id, audio.filename or "uploaded.wav",
                run_policy, run_revision, result,
            )
        except BadAudio as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except LimitExceeded as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("turn request %s failed", request_id)
            raise HTTPException(
                status_code=500,
                detail={"error": "internal_error", "request_id": request_id},
            ) from exc
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "turn id=%s audio_ms=%.1f states=%d turns=%d processing_ms=%.1f",
            request_id,
            result["audio_ms"],
            len(result["states"]),
            result["summary"]["turn_counts"]["complete"],
            result["processing_ms"],
        )
        return result

    @app.post("/v1/turn/stream")
    async def turn_stream(
        audio: UploadFile = File(...),
        sample_id: Optional[str] = None,
    ):
        """Multipart WAV in, NDJSON state/turn/done lines out.

        This is the easiest upload path for another server: one HTTP request,
        streaming response.  The WAV header/duration is validated before the
        stream starts; decode/encode errors after that are returned as an
        ``error`` line followed by end-of-stream.
        """
        request_id = uuid.uuid4().hex
        max_bytes = int(cfg.max_audio_sec * RATE * 2) + 1024 * 1024
        if audio.size is not None and audio.size > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"audio exceeds {cfg.max_audio_sec:.0f}s limit",
            )
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty upload")
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"audio exceeds {cfg.max_audio_sec:.0f}s limit",
            )
        try:
            _, frames = decode_wav_bytes(data)
        except BadAudio as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        source_ms = frames * 1000.0 / RATE
        if source_ms > cfg.max_audio_sec * 1000.0 + 1e-9:
            raise HTTPException(
                status_code=413,
                detail=f"audio is {source_ms / 1000:.2f}s; limit is {cfg.max_audio_sec:.2f}s",
            )

        async def lines():
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()

            def emit(item: Optional[dict[str, Any]]) -> None:
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError:
                    pass

            def worker() -> None:
                try:
                    engine.run_wav_stream(data, request_id, emit)
                except BadAudio as exc:
                    emit({"type": "error", "error": "bad_audio", "detail": str(exc)})
                except LimitExceeded as exc:
                    emit(
                        {
                            "type": "error",
                            "error": "limit_exceeded",
                            "detail": str(exc),
                        }
                    )
                except Exception:
                    logger.exception("turn stream %s failed", request_id)
                    emit(
                        {
                            "type": "error",
                            "error": "internal_error",
                            "request_id": request_id,
                        }
                    )
                finally:
                    emit(None)

            threading.Thread(target=worker, daemon=True).start()
            while True:
                item = await queue.get()
                if item is None:
                    break
                if sample_id and isinstance(item, dict):
                    item = {**item, "sample_id": sample_id}
                yield json.dumps(item, ensure_ascii=False) + "\n"

        logger.info("turn stream id=%s audio_ms=%.1f", request_id, source_ms)
        return StreamingResponse(
            lines(),
            media_type="application/x-ndjson",
            headers={"X-Request-ID": request_id},
        )

    async def stream_chunk(
        websocket: WebSocket,
        session: StreamSession,
        pcm: np.ndarray,
    ) -> None:
        if pcm.size == 0:
            return
        new_states = await run_in_threadpool(session.feed, pcm)
        for record, turns in new_states:
            for turn in turns:
                await websocket.send_json({"type": "turn", **turn})
            await websocket.send_json({"type": "state", **record})

    @app.websocket("/v1/stream")
    async def stream(websocket: WebSocket) -> None:
        if not limiter.try_acquire():
            await websocket.close(code=1013, reason="too many concurrent streams")
            return

        request_id = uuid.uuid4().hex
        session: Optional[StreamSession] = None
        try:
            await websocket.accept()
            session = StreamSession(engine, request_id)
            await websocket.send_json(stream_ready("soulx-turn/2", request_id))
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                raw = message.get("bytes")
                if raw is not None:
                    await stream_chunk(websocket, session, pcm16_from_bytes(raw))
                    continue
                text = message.get("text")
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "error": "invalid_json"})
                    continue
                if not isinstance(payload, dict):
                    await websocket.send_json(
                        {"type": "error", "error": "expected_json_object"}
                    )
                    continue
                kind = payload.get("type")
                if kind == "end":
                    new_states, final_turns, done = await run_in_threadpool(
                        session.finish
                    )
                    for record, turns in new_states:
                        for turn in turns:
                            await websocket.send_json({"type": "turn", **turn})
                        await websocket.send_json({"type": "state", **record})
                    for turn in final_turns:
                        await websocket.send_json({"type": "turn", **turn})
                    await websocket.send_json(
                        {"type": "done", "request_id": request_id, **done}
                    )
                    logger.info(
                        "stream id=%s audio_ms=%.1f states=%d turns=%d",
                        request_id,
                        done["audio_ms"],
                        done["states_received"],
                        done["summary"]["turn_counts"]["complete"],
                    )
                    await websocket.close(code=1000)
                    break
                if kind == "ping":
                    await websocket.send_json({"type": "pong"})
                elif kind == "audio":
                    try:
                        raw = base64.b64decode(payload.get("pcm_b64", ""), validate=True)
                    except Exception:
                        await websocket.send_json(
                            {"type": "error", "error": "invalid_base64"}
                        )
                        continue
                    await stream_chunk(websocket, session, pcm16_from_bytes(raw))
                else:
                    await websocket.send_json(
                        {"type": "error", "error": f"unknown_message:{kind}"}
                    )
        except WebSocketDisconnect:
            pass
        except BadAudio as exc:
            logger.info("stream id=%s bad audio: %s", request_id, exc)
            await safe_send_json(
                websocket, {"type": "error", "error": "bad_audio", "detail": str(exc)}
            )
            await safe_close(websocket, 1003)
        except LimitExceeded as exc:
            logger.info("stream id=%s limit: %s", request_id, exc)
            await safe_send_json(
                websocket,
                {"type": "error", "error": "limit_exceeded", "detail": str(exc)},
            )
            await safe_close(websocket, 1009)
        except Exception:
            logger.exception("stream %s failed", request_id)
            await safe_send_json(
                websocket,
                {"type": "error", "error": "internal_error", "request_id": request_id},
            )
            await safe_close(websocket, 1011)
        finally:
            limiter.release()

    @app.websocket("/v1/stream_file")
    async def stream_file(websocket: WebSocket) -> None:
        """Upload one WAV over WebSocket and stream the state timeline.

        Protocol:
          client -> optional {"type":"start","sample_id":...}
          client -> binary WAV chunks (or one complete WAV)
          client -> {"type":"end"}
          server -> processing / state / turn / done / error

        The whole file is buffered before decoding; results are streamed one
        160 ms frame at a time once processing starts.
        """
        if not limiter.try_acquire():
            await websocket.close(code=1013, reason="too many concurrent streams")
            return

        request_id = uuid.uuid4().hex
        sample_id: Optional[str] = None
        close_code = 1000
        try:
            await websocket.accept()
            await websocket.send_json(stream_ready("soulx-turn-file/2", request_id))
            chunks = bytearray()
            max_bytes = int(cfg.max_audio_sec * RATE * 2) + 2 * 1024 * 1024
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                raw = message.get("bytes")
                if raw is not None:
                    chunks.extend(raw)
                    if len(chunks) > max_bytes:
                        raise LimitExceeded(
                            f"file exceeds {cfg.max_audio_sec:.2f}s limit"
                        )
                    continue
                text = message.get("text")
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "error": "invalid_json"})
                    continue
                if not isinstance(payload, dict):
                    continue
                kind = payload.get("type")
                if kind == "end":
                    break
                if kind == "start":
                    sample_id = payload.get("sample_id") or sample_id
                    continue
                if kind == "ping":
                    await websocket.send_json({"type": "pong"})
                # "start" is accepted but not required; the payload is WAV bytes.

            if not chunks:
                raise BadAudio("empty file")

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()

            def emit(item: Optional[dict[str, Any]]) -> None:
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError:
                    pass

            def worker() -> None:
                try:
                    engine.run_wav_stream(bytes(chunks), request_id, emit)
                except BadAudio as exc:
                    emit({"type": "error", "error": "bad_audio", "detail": str(exc)})
                except LimitExceeded as exc:
                    emit(
                        {
                            "type": "error",
                            "error": "limit_exceeded",
                            "detail": str(exc),
                        }
                    )
                except Exception:
                    logger.exception("file stream %s failed", request_id)
                    emit(
                        {
                            "type": "error",
                            "error": "internal_error",
                            "request_id": request_id,
                        }
                    )
                finally:
                    emit(None)

            threading.Thread(target=worker, daemon=True).start()
            while True:
                item = await queue.get()
                if item is None:
                    break
                if sample_id and isinstance(item, dict):
                    item = {**item, "sample_id": sample_id}
                await websocket.send_json(item)
                if item.get("type") == "error":
                    error = item.get("error")
                    close_code = (
                        1003
                        if error == "bad_audio"
                        else 1009
                        if error == "limit_exceeded"
                        else 1011
                    )
            await websocket.close(code=close_code)
        except WebSocketDisconnect:
            pass
        except BadAudio as exc:
            logger.info("file stream %s bad audio: %s", request_id, exc)
            await safe_send_json(
                websocket, {"type": "error", "error": "bad_audio", "detail": str(exc)}
            )
            await safe_close(websocket, 1003)
        except LimitExceeded as exc:
            logger.info("file stream %s limit: %s", request_id, exc)
            await safe_send_json(
                websocket,
                {"type": "error", "error": "limit_exceeded", "detail": str(exc)},
            )
            await safe_close(websocket, 1009)
        except Exception:
            logger.exception("file stream %s failed", request_id)
            await safe_send_json(
                websocket,
                {"type": "error", "error": "internal_error", "request_id": request_id},
            )
            await safe_close(websocket, 1011)
        finally:
            limiter.release()

    def _kv_len(session: StreamSession) -> Optional[int]:
        decoder = getattr(session.stream, "decoder", None)
        cache = getattr(decoder, "cache", None) if decoder is not None else None
        if cache is None:
            return 0
        try:
            return int(cache.get_seq_length())
        except Exception:
            return None

    def _frame_available_wall(session: StreamSession, state: dict[str, Any]) -> Optional[float]:
        """回传使该模型帧可计算的首个输入块的客户端时间，而非最后一个包的时间。"""
        needed_ms = float(state["frame_end_ms"]) + LOOKAHEAD_MS
        for end_ms, wall_ms in getattr(session, "client_wall_marks", []):
            if end_ms + 0.01 >= needed_ms:
                return wall_ms
        return getattr(session, "client_wall_ms", None)

    def _compat_state(
        session: StreamSession,
        state: dict[str, Any],
        wall_ms: Optional[float],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "frame_start_ms": int(round(state["frame_start_ms"])),
            "frame_end_ms": int(round(state["frame_end_ms"])),
            "state": COMPAT_STATE_MAP.get(state["state"], state["state"]),
            "raw_state": COMPAT_STATE_MAP.get(
                state.get("model_state", "idle"), state.get("model_state", "idle")
            ),
            "confidence": state.get("confidence", 0.0),
            "probabilities": state.get("probabilities", {}),
            "kv_cache_len": _kv_len(session),
            "server_inference_ms": state.get("server_inference_ms"),
        }
        if wall_ms is not None:
            payload["audio_available_client_wall_ms"] = wall_ms
        return payload

    @app.websocket("/v1/decision")
    @app.websocket("/turn")
    async def compat_turn(websocket: WebSocket) -> None:
        """Compatibility endpoint for fdb_decision_eval's SoulXRemoteAdapter.

        The adapter speaks JSON text frames:
          {"type":"audio","session_id":...,"audio":base64(float32),
           "chunk_start_ms":..., "chunk_end_ms":..., "client_wall_ms":...}
          {"type":"end","session_id":...}
          {"type":"reset","session_id":...}
          {"type":"ping","session_id":...}

        We keep one StreamSession per session_id on this connection and reply
        with the reference ``turn_state`` shape.  State names are mapped
        complete->speak, incomplete->wait; frame_end_ms is emitted as int.
        """
        if not limiter.try_acquire():
            await websocket.close(code=1013, reason="too many concurrent streams")
            return

        public_decision = websocket.url.path == "/v1/decision"
        sessions: dict[str, StreamSession] = {}
        try:
            await websocket.accept()
            await websocket.send_json(
                {"type": "ready", "protocol": "semantic-vad-decision/1" if public_decision else "soulx-turn-compat/1"}
            )
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                text = message.get("text")
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                kind = payload.get("type")
                sid = str(payload.get("session_id") or "")
                if kind == "reset":
                    sessions.pop(sid, None)
                    continue
                if kind == "ping":
                    await websocket.send_json({"type": "pong", "session_id": sid})
                    continue
                if kind == "audio":
                    if not sid:
                        continue
                    session = sessions.get(sid)
                    if session is None:
                        session = StreamSession(engine, uuid.uuid4().hex)
                        sessions[sid] = session
                    try:
                        raw = base64.b64decode(
                            payload.get("audio", ""), validate=True
                        )
                        if len(raw) % 4:
                            raise ValueError(
                                "float32 payload must be 4-byte aligned"
                            )
                        pcm = np.frombuffer(raw, dtype="<f4").astype(np.float32)
                    except Exception as exc:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "error": "bad_audio",
                                "detail": str(exc),
                                "session_id": sid,
                            }
                        )
                        continue
                    wall = payload.get("client_wall_ms")
                    session.client_wall_ms = (
                        float(wall) if isinstance(wall, (int, float)) else None
                    )
                    # 客户端分块的时间轴必须连续；一个会话只处理一条音频流。
                    expected_start = session.source_samples * 1000.0 / RATE
                    chunk_start = payload.get("chunk_start_ms")
                    chunk_end = payload.get("chunk_end_ms")
                    actual_end = expected_start + pcm.size * 1000.0 / RATE
                    if (
                        not isinstance(chunk_start, (int, float))
                        or not isinstance(chunk_end, (int, float))
                        or abs(float(chunk_start) - expected_start) > 1.0
                        or abs(float(chunk_end) - actual_end) > 1.0
                    ):
                        await websocket.send_json({"type": "error", "error": "bad_audio_clock", "session_id": sid, "expected_start_ms": round(expected_start, 3), "expected_end_ms": round(actual_end, 3)})
                        continue
                    if not hasattr(session, "client_wall_marks"):
                        session.client_wall_marks = []
                    session.client_wall_marks.append((actual_end, session.client_wall_ms))
                    try:
                        new_states = await run_in_threadpool(session.feed, pcm)
                    except Exception as exc:
                        logger.exception("compat turn %s feed failed", sid)
                        await websocket.send_json(
                            {
                                "type": "error",
                                "error": "internal_error",
                                "detail": str(exc),
                                "session_id": sid,
                            }
                        )
                        await websocket.send_json(
                            {
                                "type": "done",
                                "session_id": sid,
                                "frames": len(session.states),
                            }
                        )
                        sessions.pop(sid, None)
                        continue
                    for state, turns in new_states:
                        if public_decision:
                            await websocket.send_json(decision_state(
                                state, session_id=sid,
                                policy_revision=session.policy_revision,
                                policy_fingerprint=session.policy_fingerprint,
                                available_client_wall_ms=_frame_available_wall(session, state),
                                kv_cache_len=_kv_len(session),
                            ))
                            for turn in turns:
                                await websocket.send_json(decision_event(
                                    turn, session_id=sid,
                                    policy_revision=session.policy_revision,
                                ))
                        else:
                            await websocket.send_json({
                                "type": "turn_state", "session_id": sid,
                                "state": _compat_state(session, state, session.client_wall_ms),
                            })
                    continue
                if kind == "end":
                    session = sessions.pop(sid, None)
                    if session is None:
                        await websocket.send_json(
                            {"type": "done", "session_id": sid, "frames": 0}
                        )
                        continue
                    try:
                        new_states, final_turns, done = await run_in_threadpool(
                            lambda: session.finish(append_tail=False)
                        )
                    except Exception as exc:
                        logger.exception("compat turn %s end failed", sid)
                        await websocket.send_json(
                            {
                                "type": "error",
                                "error": "internal_error",
                                "detail": str(exc),
                                "session_id": sid,
                            }
                        )
                        await websocket.send_json(
                            {
                                "type": "done",
                                "session_id": sid,
                                "frames": len(session.states),
                            }
                        )
                        continue
                    for state, turns in new_states:
                        if public_decision:
                            await websocket.send_json(decision_state(
                                state, session_id=sid,
                                policy_revision=session.policy_revision,
                                policy_fingerprint=session.policy_fingerprint,
                                available_client_wall_ms=_frame_available_wall(session, state),
                                kv_cache_len=_kv_len(session),
                            ))
                            for turn in turns:
                                await websocket.send_json(decision_event(
                                    turn, session_id=sid,
                                    policy_revision=session.policy_revision,
                                ))
                        else:
                            await websocket.send_json({
                                "type": "turn_state", "session_id": sid,
                                "state": _compat_state(session, state, getattr(session, "client_wall_ms", None)),
                            })
                    if public_decision:
                        for turn in final_turns:
                            await websocket.send_json(decision_event(
                                turn, session_id=sid,
                                policy_revision=session.policy_revision,
                            ))
                    await websocket.send_json(
                        {
                            "type": "done",
                            "session_id": sid,
                            "frames": len(session.states),
                            "summary": done.get("summary"),
                            **({"policy_revision": session.policy_revision, "policy_fingerprint": session.policy_fingerprint} if public_decision else {}),
                        }
                    )
                    continue
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("compat turn websocket failed")
        finally:
            limiter.release()

    return app


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("SOULX_MODEL", DEFAULT_MODEL),
        help="five-class checkpoint directory",
    )
    parser.add_argument(
        "--glm-tokenizer",
        default=os.environ.get("SOULX_GLM_TOKENIZER", str(DEFAULT_GLM_TOKENIZER)),
        help="GLM-4-Voice / WhisperVQ tokenizer directory",
    )
    parser.add_argument(
        "--speech-tokenizer-root",
        default=os.environ.get(
            "SOULX_SPEECH_TOKENIZER_ROOT", str(DEFAULT_SPEECH_TOKENIZER_ROOT)
        ),
        help="directory containing speech_tokenizer/ (fallback encoder import)",
    )
    parser.add_argument(
        "--device", default=os.environ.get("SOULX_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default=os.environ.get("SOULX_DTYPE", "auto"),
    )
    parser.add_argument(
        "--bias",
        type=float,
        default=None,
        help=(
            "complete-class logit bias; calibrate per checkpoint/data. "
            "Default: 1.25 when no --turn-config/--policy-store exists; "
            "otherwise keep the config/store value unless passed explicitly."
        ),
    )
    parser.add_argument(
        "--hold-ms",
        type=int,
        default=None,
        help=(
            "confirmation window in ms (0 = confirm immediately). "
            "Default: 240 without --preset/--turn-config; otherwise keep the "
            "preset/config value unless this flag is passed explicitly."
        ),
    )
    parser.add_argument(
        "--trailing-ms",
        type=float,
        default=float(os.environ.get("SOULX_TRAILING_MS", "600")),
        help="silence appended at end-of-stream",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=os.environ.get("SOULX_PRESET") or None,
        help="named turn-policy preset",
    )
    parser.add_argument(
        "--turn-config",
        default=os.environ.get("SOULX_TURN_CONFIG") or None,
        help="path to a turn_policy.json",
    )
    parser.add_argument(
        "--policy-store",
        default=os.environ.get("SOULX_POLICY_STORE", str(REPO / "config/policy/inference_policy.json")),
        help=(
            "single active JSON policy file for UI saves and direct edits; loaded at startup "
            "before --turn-config. Empty string disables persistence."
        ),
    )
    parser.add_argument("--data-root", default=os.environ.get("SOULX_DATA_ROOT", "."), help="root containing batch manifest and WAV paths")
    parser.add_argument("--results-root", default=os.environ.get("SOULX_RESULTS_ROOT", "runs"), help="root for saved batch runs")
    parser.add_argument(
        "--max-audio-sec",
        type=float,
        default=float(os.environ.get("SOULX_MAX_AUDIO_SEC", "30")),
        help="per-request/stream duration limit",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("SOULX_BATCH_SIZE", "8")),
        help="encoder windows per batch for the HTTP endpoint",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=int(os.environ.get("SOULX_MAX_SESSIONS", "4")),
        help="concurrent WebSocket sessions",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help="optional CORS origin (repeatable)",
    )
    parser.add_argument("--host", default=os.environ.get("SOULX_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SOULX_PORT", "8000")))
    parser.add_argument(
        "--log-level",
        choices=("debug", "info", "warning", "error"),
        default=os.environ.get("SOULX_LOG_LEVEL", "info"),
    )
    args = parser.parse_args(argv)
    if args.hold_ms is not None and args.hold_ms < 0:
        parser.error("--hold-ms must be nonnegative")
    if args.bias is not None and not math.isfinite(args.bias):
        parser.error("--bias must be finite")
    if not math.isfinite(args.trailing_ms) or args.trailing_ms < 0:
        parser.error("--trailing-ms must be finite and nonnegative")
    if not math.isfinite(args.max_audio_sec) or args.max_audio_sec <= 0:
        parser.error("--max-audio-sec must be finite and positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_sessions < 1:
        parser.error("--max-sessions must be positive")
    return args


def build_config(args: argparse.Namespace) -> ServerConfig:
    store = Path(args.policy_store).resolve() if args.policy_store else None
    # 同一份策略文件是运行时唯一来源：手工编辑和网页保存都写 policy_store。
    # turn_config 只在策略文件尚不存在时作为首次启动的种子配置。
    base_path = str(store) if store is not None and store.is_file() else args.turn_config
    policy = load_policy(base_path, args.preset)
    if args.bias is not None:
        policy["runtime"]["score"]["complete_bias"]["value"] = float(args.bias)
    elif base_path is None:
        policy["runtime"]["score"]["complete_bias"]["value"] = 1.25
    if args.hold_ms is not None:
        policy["runtime"]["events"]["hold_ms"] = int(args.hold_ms)
    elif not args.preset and base_path is None:
        # Server default for the shipped v1 checkpoint.  A preset or explicit
        # config/store keeps its own hold (e.g. v7 uses 400 ms).
        policy["runtime"]["events"]["hold_ms"] = 240
    validate_policy(policy)
    return ServerConfig(
        model=str(args.model),
        glm_tokenizer=Path(args.glm_tokenizer),
        speech_tokenizer_root=Path(args.speech_tokenizer_root)
        if args.speech_tokenizer_root
        else None,
        device=args.device,
        dtype=args.dtype,
        trailing_ms=float(args.trailing_ms),
        max_audio_sec=float(args.max_audio_sec),
        batch_size=int(args.batch_size),
        max_sessions=int(args.max_sessions),
        allow_origins=list(args.allow_origin or []),
        preset=args.preset,
        turn_config=str(args.turn_config) if args.turn_config else None,
        policy_store=store,
        policy=policy,
        data_root=Path(args.data_root).resolve(),
        results_root=Path(args.results_root).resolve(),
    )


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = build_config(args)
    logger.info(
        "starting turn API model=%s device=%s dtype=%s bias=%.3f hold_ms=%d",
        cfg.model,
        cfg.device,
        cfg.dtype,
        cfg.policy["runtime"]["score"]["complete_bias"]["value"],
        cfg.policy["runtime"]["events"]["hold_ms"],
    )
    app = create_app(cfg)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
