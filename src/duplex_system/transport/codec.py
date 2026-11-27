"""Validate and serialize HTTP payloads at the transport boundary."""

import json
from typing import Any, Dict


def decode_json(payload: bytes) -> Dict[str, Any]:
    try:
        value = json.loads(payload or b"{}")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("invalid_json") from exc
    if not isinstance(value, dict):
        raise ValueError("json_body_must_be_object")
    return value


def validate_pcm_packet(payload: bytes, max_bytes: int) -> None:
    if not payload:
        raise ValueError("empty_audio_packet")
    if len(payload) > max_bytes:
        raise ValueError("audio_packet_too_large")
    if len(payload) % 2:
        raise ValueError("pcm_s16le_requires_even_bytes")
