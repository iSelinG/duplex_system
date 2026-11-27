"""读取组合与组件 JSON，提供生效配置并持久化可编辑开关。"""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class RuntimeConfig:
    """用于创建会话的已解析组合配置及组件配置。"""
    root: Path
    system: Dict[str, Any]
    profile: Dict[str, Any]
    transport: Dict[str, Any]
    acoustic_vad: Dict[str, Any]
    semantic_turn: Dict[str, Any]
    asr: Dict[str, Any]
    llm: Dict[str, Any]
    tts: Dict[str, Any]
    turn_policy: Dict[str, Any]
    semantic_postprocess: Optional[Dict[str, Any]] = None


def _read(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_config(project_root: Path, profile_name: str = "") -> RuntimeConfig:
    config_root = project_root / "config"
    system = _read(config_root / "system.json")
    selected = profile_name or system["default_profile"]
    if not selected or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in selected):
        raise ValueError("invalid_profile_name")
    profile = _read(config_root / "profiles" / f"{selected}.json")
    components = profile["components"]
    return RuntimeConfig(
        root=project_root,
        system=system,
        profile=profile,
        transport=_read(config_root / "transports" / f"{profile['transport']}.json"),
        acoustic_vad=_read(config_root / "components" / f"{components['acoustic_vad']}.json"),
        semantic_turn=_read(config_root / "components" / f"{components['semantic_turn']}.json"),
        asr=_read(config_root / "components" / f"{components['asr']}.json"),
        llm=_read(config_root / "components" / f"{components['llm']}.json"),
        tts=_read(config_root / "components" / f"{components['tts']}.json"),
        turn_policy=_read(config_root / "policies" / f"{profile['policies']['turn']}.json"),
        semantic_postprocess=_read(config_root / "policies" / f"{profile['policies'].get('semantic_vad', 'default_semantic_vad')}.json"),
    )


def public_config(config: RuntimeConfig) -> Dict[str, Any]:
    mutable = [
        "incomplete_timeout_ms", "incomplete_timeout_enabled", "complete_grace_period_ms", "allow_complete_without_nonidle",
        "backchannel_interrupts", "nonidle_interrupts_response", "invalid_transition_action", "history_commit_mode",
    ]
    profiles = []
    profile_dir = config.root / "config" / "profiles"
    for path in sorted(profile_dir.glob("*.json")):
        try:
            profile = _read(path)
            semantic_key = profile["components"]["semantic_turn"]
            semantic = _read(config.root / "config" / "components" / f"{semantic_key}.json")
            profiles.append({
                "name": profile["name"],
                "semantic_model": semantic.get("name", semantic_key),
                "asr": profile["components"].get("asr", "asr_none"),
                "response_enabled": profile.get("response_enabled", True),
            })
        except (KeyError, OSError, ValueError):
            continue
    return {
        "profile": config.profile,
        "available_profiles": profiles,
        "transport": config.transport,
        "components": {
            "acoustic_vad": config.acoustic_vad,
            "semantic_turn": config.semantic_turn,
            "asr": config.asr,
            "llm": config.llm,
            "tts": config.tts,
        },
        "turn_policy": config.turn_policy,
        "semantic_postprocess": config.semantic_postprocess or {},
        "policy_schema": {"mutable_fields": mutable, "scope": "session_or_config", "persist_supported": True},
    }


def persist_turn_policy(config: RuntimeConfig, values: Dict[str, Any]) -> str:
    """原子写入已经校验的当前话轮策略。"""
    policy_name = config.profile["policies"]["turn"]
    path = config.root / "config" / "policies" / f"{policy_name}.json"
    encoded = json.dumps(values, ensure_ascii=False, indent=2) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    config.turn_policy.clear()
    config.turn_policy.update(values)
    return str(path.relative_to(config.root))


def persist_semantic_inference(config: RuntimeConfig, values: Dict[str, Any]) -> str:
    allowed = {
        "enable_far_field_filter", "enable_boundary_rejudge",
        "enable_incomplete_wait", "enable_idle_history_reset",
    }
    if set(values) - allowed or any(not isinstance(value, bool) for value in values.values()):
        raise ValueError("invalid_semantic_inference_settings")
    component_name = config.profile["components"]["semantic_turn"]
    path = config.root / "config" / "components" / f"{component_name}.json"
    component = _read(path)
    if component.get("name") != "soulx_local":
        raise ValueError("semantic_inference_settings_unsupported_for_selected_model")
    inference = dict(component.get("inference", {}))
    inference.update(values)
    component["inference"] = inference
    encoded = json.dumps(component, ensure_ascii=False, indent=2) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    config.semantic_turn.clear()
    config.semantic_turn.update(component)
    return str(path.relative_to(config.root))
