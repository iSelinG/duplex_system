"""下游评测 WebSocket 的公开状态协议；与模型和网页实现解耦。"""

from __future__ import annotations

from typing import Any, Optional


STATES = frozenset(("idle", "nonidle", "complete", "incomplete", "backchannel"))


def decision_state(
    record: dict[str, Any],
    *,
    session_id: str,
    policy_revision: int,
    policy_fingerprint: str,
    available_client_wall_ms: Optional[float] = None,
    kv_cache_len: Optional[int] = None,
) -> dict[str, Any]:
    """一帧音频形成一条可审计五态；output_state 才是服务向外提供的状态。"""
    raw = record.get("model_state")
    decoded = record.get("state")
    output = record.get("reported")
    if not all(value in STATES for value in (raw, decoded, output)):
        raise ValueError("state record must contain three valid five-state labels")
    payload = {
        "type": "turn_state",
        "session_id": session_id,
        "frame_start_ms": record["frame_start_ms"],
        "frame_end_ms": record["frame_end_ms"],
        "decision_ms": record["decision_ms"],
        "raw_state": raw,
        "decoded_state": decoded,
        "output_state": output,
        "state": output,
        "probabilities": record.get("probabilities", {}),
        "confidence": record.get("confidence", 0.0),
        "corrections": record.get("corrections", []),
        "notices": record.get("notices", []),
        "policy_revision": policy_revision,
        "policy_fingerprint": policy_fingerprint,
        "kv_cache_len": kv_cache_len,
        "server_inference_ms": record.get("server_inference_ms"),
    }
    if available_client_wall_ms is not None:
        payload["audio_available_client_wall_ms"] = available_client_wall_ms
    return payload


def decision_event(
    turn: dict[str, Any], *, session_id: str, policy_revision: int
) -> dict[str, Any]:
    """候选的最终命运；confirm 才表示服务完成端点确认。"""
    return {
        "type": "decision_event",
        "session_id": session_id,
        "event": turn,
        "policy_revision": policy_revision,
    }
