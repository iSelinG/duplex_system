"""服务器侧音频清单运行与结果索引；评测 GT 和动作评分由外部 FDB 负责。"""

from __future__ import annotations

import json
import hashlib
import re
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def under_root(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"path must be within {root}") from exc
    return resolved


def read_manifest(path: Path, data_root: Path) -> list[dict[str, Any]]:
    path = under_root(path, data_root)
    if not path.is_file():
        raise ValueError(f"manifest not found: {path}")
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"manifest line {line_no} must be an object")
        sample_id = str(row.get("sample_id") or row.get("id") or line_no)
        audio = row.get("audio_path") or row.get("audio") or row.get("wav")
        if not audio:
            raise ValueError(f"manifest line {line_no} has no audio_path")
        wav = Path(str(audio))
        if not wav.is_absolute():
            wav = path.parent / wav
        wav = under_root(wav, data_root)
        if not wav.is_file():
            raise ValueError(f"audio not found: {wav}")
        rows.append({"sample_id": sample_id, "audio_path": wav, "label": row.get("gold_state") or row.get("label")})
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("sample_id must be unique")
    return rows


def read_audio_folder(path: Path, data_root: Path) -> list[dict[str, Any]]:
    """从数据根目录内的文件夹读取 WAV；文件名作为样本 ID。"""
    folder = under_root(path, data_root)
    if not folder.is_dir():
        raise ValueError(f"audio folder not found: {folder}")
    paths = sorted(item for item in folder.iterdir() if item.is_file() and item.suffix.lower() == ".wav")
    if not paths:
        raise ValueError(f"audio folder has no WAV files: {folder}")
    return [{"sample_id": item.name, "audio_path": item, "label": None} for item in paths]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def model_identity(model_path: str) -> dict[str, Any]:
    """记录可核对的模型来源；目录名只是版本标签，不冒充权重内容哈希。"""
    path = Path(model_path).expanduser()
    config = path / "config.json"
    return {
        "version_label": path.name,
        "checkpoint_path": str(path),
        "checkpoint_exists": path.exists(),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest() if config.is_file() else None,
    }


def enabled_strategies(policy: dict[str, Any]) -> list[dict[str, Any]]:
    """列出开启的可选规则及其完整参数，便于复现；固定流程不算可选策略。"""
    from runtime.policy.catalog import STRATEGIES
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for item in STRATEGIES:
        path = item["path"]
        if not path.endswith(".enabled"):
            continue
        node: Any = policy
        for part in path.split("."):
            node = node[part]
        if not node:
            continue
        parent_path = path.removesuffix(".enabled")
        if parent_path in seen:
            continue
        seen.add(parent_path)
        config: Any = policy
        for part in parent_path.split("."):
            config = config[part]
        result.append({"name": item["name"], "path": parent_path, "parameters": config})
    # 确认窗以时长而非 enabled 字段控制，单独记录。
    hold = policy["runtime"]["events"]["hold_ms"]
    if hold > 0:
        result.append({"name": "结束确认等待", "path": "runtime.events.hold_ms",
                       "parameters": {"hold_ms": hold, "hold_scope": policy["runtime"]["events"]["hold_scope"]}})
    return result


def statistics(status: dict[str, Any], policy: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """一份自包含的运行统计，不把外部 native_metrics 当成本次计算结果。"""
    return {
        "schema_version": 1,
        "run_id": status["run_id"],
        "started_at": status["started_at"],
        "finished_at": result.get("finished_at"),
        "status": result["status"],
        "model": model_identity(status["model_path"]),
        "policy_revision": status["policy_revision"],
        "policy_fingerprint": status["policy_fingerprint"],
        "enabled_strategies": enabled_strategies(policy),
        "policy_snapshot": policy,
        "input": {"kind": status["input_kind"], "path": status["input_path"],
                  "selected_samples": status["selected_samples"]},
        "result": {key: result.get(key) for key in
                   ("completed_samples", "n_errors", "output_state_counts", "confirmed_turns", "errors")},
    }


class RunManager:
    """每次运行固定模型策略快照；新策略只影响之后启动的运行。"""

    def __init__(self, engine: Any, data_root: Path, results_root: Path):
        self.engine = engine
        self.data_root = data_root.resolve()
        self.results_root = results_root.resolve()
        self.results_root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()

    def list_runs(self) -> list[dict[str, Any]]:
        with self.lock:
            active = [dict(item) for item in self.jobs.values()]
        known = {item["run_id"] for item in active}
        for folder in sorted(self.results_root.iterdir(), reverse=True):
            if not folder.is_dir() or folder.name in known or not RUN_ID.fullmatch(folder.name):
                continue
            summary = folder / "summary.json"
            if summary.is_file():
                try:
                    active.append(json.loads(summary.read_text(encoding="utf-8")))
                except (ValueError, OSError):
                    continue
        return active

    def get_run(self, run_id: str) -> dict[str, Any]:
        if not RUN_ID.fullmatch(run_id):
            raise ValueError("invalid run_id")
        with self.lock:
            item = self.jobs.get(run_id)
            if item is not None and item.get("status") == "running":
                return dict(item)
        folder = self.results_root / run_id
        summary = folder / "summary.json"
        if not summary.is_file():
            raise ValueError("run not found")
        result = json.loads(summary.read_text(encoding="utf-8"))
        metrics = folder / "native_metrics.json"
        if metrics.is_file():
            result["external_metrics"] = {
                "source": str(metrics),
                "status": "external_unverified",
                "note": "外部评测文件；本服务未计算或验证其指标与本次策略一致。",
                "data": json.loads(metrics.read_text(encoding="utf-8")),
            }
        return result

    def start(self, manifest: str | None = None, sample_id: str | None = None, run_id: str | None = None,
              audio_folder: str | None = None) -> dict[str, Any]:
        if bool(manifest) == bool(audio_folder):
            raise ValueError("provide exactly one of manifest or audio_folder")
        input_path = Path(manifest or audio_folder or "")
        if not input_path.is_absolute():
            input_path = self.data_root / input_path
        rows = read_manifest(input_path, self.data_root) if manifest else read_audio_folder(input_path, self.data_root)
        if sample_id:
            rows = [row for row in rows if row["sample_id"] == sample_id]
            if not rows:
                raise ValueError(f"sample_id not found: {sample_id}")
        run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
        if not RUN_ID.fullmatch(run_id):
            raise ValueError("invalid run_id")
        folder = self.results_root / run_id
        folder.mkdir(exist_ok=False)
        with self.engine.policy_lock:
            policy = json.loads(json.dumps(self.engine.policy))
            revision = self.engine.policy_revision
        from runtime.policy.config import fingerprint
        status = {
            "run_id": run_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "model_path": str(self.engine.cfg.model),
            "input_kind": "manifest" if manifest else "audio_folder",
            "input_path": str(input_path.resolve()),
            "manifest_path": str(input_path.resolve()) if manifest else None,
            "results_path": str(folder),
            "selected_samples": len(rows),
            "completed_samples": 0,
            "policy_revision": revision,
            "policy_fingerprint": fingerprint(policy),
        }
        with self.lock:
            self.jobs[run_id] = status
        threading.Thread(target=self._run, args=(rows, folder, policy, status), daemon=True).start()
        return dict(status)

    def _run(self, rows: list[dict[str, Any]], folder: Path, policy: dict[str, Any], status: dict[str, Any]) -> None:
        states, turns, samples = [], [], []
        errors = []
        try:
            for row in rows:
                sid = row["sample_id"]
                try:
                    result = self.engine.run_wav_bytes(row["audio_path"].read_bytes(), sid, policy=policy)
                    states.extend({"sample_id": sid, **item} for item in result["states"])
                    turns.extend({"sample_id": sid, **item} for item in result["turns"])
                    samples.append({"sample_id": sid, "label": row["label"], "audio_path": str(row["audio_path"]), "audio_ms": result["audio_ms"], "state_counts": result["summary"]["state_counts"], "turn_counts": result["summary"]["turn_counts"], "error": None})
                except Exception as exc:
                    errors.append({"sample_id": sid, "error": f"{type(exc).__name__}: {exc}"})
                    samples.append({"sample_id": sid, "label": row["label"], "audio_path": str(row["audio_path"]), "error": errors[-1]["error"]})
                with self.lock:
                    status["completed_samples"] += 1
            counts = Counter(item["reported"] for item in states)
            summary = {**status, "status": "completed", "n_errors": len(errors), "output_state_counts": dict(counts), "confirmed_turns": sum(item["state"] == "complete" for item in turns), "errors": errors}
            summary["finished_at"] = datetime.now(timezone.utc).isoformat()
            _write_jsonl(folder / "states.jsonl", states)
            _write_jsonl(folder / "turns.jsonl", turns)
            _write_jsonl(folder / "samples.jsonl", samples)
            _write_json(folder / "run_manifest.json", {
                **{key: status[key] for key in ("run_id", "model_path", "input_kind", "input_path", "manifest_path", "results_path", "policy_revision", "policy_fingerprint")},
                "policy": policy,
                "samples": [{"sample_id": row["sample_id"], "audio_path": str(row["audio_path"]), "label": row["label"]} for row in rows],
            })
            _write_json(folder / "summary.json", summary)
            _write_json(folder / "statistics.json", statistics(status, policy, summary))
        except Exception as exc:
            summary = {**status, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                       "finished_at": datetime.now(timezone.utc).isoformat()}
            _write_json(folder / "summary.json", summary)
            _write_json(folder / "statistics.json", statistics(status, policy, summary))
        with self.lock:
            self.jobs[status["run_id"]] = summary

    def record_single(self, request_id: str, source_name: str, policy: dict[str, Any],
                      revision: int, result: dict[str, Any]) -> str:
        """页面上传的单条 WAV 也生成独立统计文件；不保存原始音频字节。"""
        from runtime.policy.config import fingerprint
        run_id = f"single_{request_id}"
        folder = self.results_root / run_id
        folder.mkdir(exist_ok=False)
        now = datetime.now(timezone.utc).isoformat()
        status = {
            "run_id": run_id, "started_at": now, "model_path": str(self.engine.cfg.model),
            "input_kind": "uploaded_wav", "input_path": source_name, "selected_samples": 1,
            "policy_revision": revision, "policy_fingerprint": fingerprint(policy),
        }
        finished = {**status, "status": "completed", "finished_at": datetime.now(timezone.utc).isoformat(),
                    "completed_samples": 1, "n_errors": 0,
                    "output_state_counts": result["summary"]["state_counts"],
                    "confirmed_turns": result["summary"]["turn_counts"].get("complete", 0), "errors": []}
        _write_json(folder / "run_manifest.json", {**status, "policy": policy})
        _write_json(folder / "summary.json", finished)
        _write_json(folder / "statistics.json", statistics(status, policy, finished))
        return run_id
