"""策略工作台的配置、文件运行和下游协议回归测试。"""

import json
import base64
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from serving.batch_runs import RunManager, read_manifest
from serving.protocol import decision_state
from soulx_swift.policy.catalog import catalog, validate_serving_policy
from soulx_swift.policy.config import DEFAULT, FSM_5CLASS, load_policy, validate_policy
from soulx_swift.policy.core import decide_block
from soulx_swift.policy.events import EventStream


def test_catalog_paths_are_real_and_ui_table_can_be_activated():
    entries = catalog()["strategies"]
    assert len(entries) >= 30
    for item in entries:
        assert item["origin"]
        node = DEFAULT
        for part in item["path"].split("."):
            node = node[part]
        assert node == item["default"]
    policy = load_policy()
    policy["runtime"]["score"]["fsm"]["table"] = {"enabled": True, "allowed": FSM_5CLASS}
    validate_policy(policy)
    assert "_ALLOWED_NEXT_STATES" in catalog()["fsm_table_origins"]["old"]
    assert "本工程" in catalog()["fsm_table_origins"]["five_class"]


def test_fsm_modes_and_config_roundtrip(tmp_path):
    """无约束、参考表与扩展表须改变同一组 logits 的候选。"""
    from runtime.policy.config import OLD_FSM_TABLE

    raw = torch.tensor([[0.0, 2.0, 1.0, 0.0, 8.0]])
    previous = torch.tensor([1])  # 上一块 nonidle
    policy = load_policy()
    policy["runtime"]["block"]["nonidle_to_idle_verdict"]["enabled"] = False
    fsm = policy["runtime"]["score"]["fsm"]

    def selected():
        return int(decide_block(raw, previous, policy["runtime"]).state[0])

    assert selected() == 4  # 不启用约束，模型可选 backchannel
    fsm["table"] = {"enabled": True, "allowed": OLD_FSM_TABLE}
    assert selected() == 1  # 旧表屏蔽 nonidle -> backchannel
    fsm["table"]["allowed"] = FSM_5CLASS
    assert selected() == 4  # 五态表允许
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    assert load_policy(path)["runtime"]["score"]["fsm"]["table"]["allowed"] == FSM_5CLASS
    fsm["exclude_backchannel"] = True
    with pytest.raises(ValueError, match="unknown policy field"):
        validate_policy(policy)  # 删除的规则不能作为隐藏配置继续生效


def test_inactive_or_unknown_switch_is_rejected():
    policy = load_policy()
    policy["runtime"]["events"]["confirm"]["enabled"] = False
    with pytest.raises(ValueError, match="fixed"):
        validate_policy(policy)
    policy = load_policy()
    policy["runtime"]["score"]["imaginary"] = {"enabled": True}
    with pytest.raises(ValueError, match="unknown policy field"):
        validate_policy(policy)


def test_online_service_rejects_strategies_without_acoustic_vad_evidence():
    for path in (("cancel", "while_voiced"), ("always_idle", "enabled"), ("round_resume", "enabled")):
        policy = load_policy()
        node = policy["runtime"]["events"]
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = True
        with pytest.raises(ValueError, match="acoustic VAD"):
            validate_serving_policy(policy)
    policy = load_policy()
    policy["runtime"]["events"]["far_field_reset"]["enabled"] = True
    with pytest.raises(ValueError, match="require_no_speech=false"):
        validate_serving_policy(policy)
    policy["runtime"]["events"]["far_field_reset"]["require_no_speech"] = False
    validate_serving_policy(policy)


@pytest.mark.parametrize("field,raw,previous,speaking,expected_off,expected_on", [
    ("force_first_nonidle", [8, 7, 0, 0, 0], -1, False, 0, 1),
    ("raw_complete_gate", [0, 0, 2, 1.9, 1.9], 1, True, 2, 1),
])
def test_block_switch_changes_actual_decision(field, raw, previous, speaking, expected_off, expected_on):
    policy = load_policy()
    if field == "raw_complete_gate":
        policy["runtime"]["block"][field]["max_raw_complete_prob"] = 0.5
    states = []
    for enabled in (False, True):
        policy["runtime"]["block"][field]["enabled"] = enabled
        decision = decide_block(torch.tensor([raw], dtype=torch.float), torch.tensor([previous]), policy["runtime"], speaking=speaking)
        states.append(int(decision.state[0]))
    assert states == [expected_off, expected_on]


def test_decision_protocol_preserves_three_layers_and_strategy_version():
    row = {"model_state": "complete", "state": "complete", "reported": "nonidle", "frame_start_ms": 0, "frame_end_ms": 160, "decision_ms": 200, "corrections": ["confidence_correction"]}
    out = decision_state(row, session_id="a", policy_revision=7, policy_fingerprint="abc", available_client_wall_ms=123.4)
    assert (out["raw_state"], out["decoded_state"], out["output_state"]) == ("complete", "complete", "nonidle")
    assert out["state"] == "nonidle" and out["policy_revision"] == 7
    assert out["audio_available_client_wall_ms"] == 123.4


def test_real_engine_policy_update_persists_then_changes_new_revision(tmp_path):
    from serving.server import Engine
    engine = object.__new__(Engine)
    engine.cfg = SimpleNamespace(policy_store=tmp_path / "inference_policy.json")
    engine.policy_lock = threading.Lock()
    engine.policy = load_policy()
    engine.policy_revision = 0
    updated = load_policy()
    updated["runtime"]["block"]["force_first_nonidle"]["enabled"] = True
    saved, revision = Engine.update_policy(engine, updated)
    assert revision == 1 and saved == updated
    assert json.loads(engine.cfg.policy_store.read_text()) == updated
    assert engine.policy["runtime"]["block"]["force_first_nonidle"]["enabled"]
    bad = load_policy()
    bad["runtime"]["events"]["always_idle"]["enabled"] = True
    with pytest.raises(ValueError, match="acoustic VAD"):
        Engine.update_policy(engine, bad)
    assert json.loads(engine.cfg.policy_store.read_text()) == updated


def test_direct_file_edit_is_loaded_on_restart_and_changes_block_decision(tmp_path):
    """路径 A：手工改唯一策略文件，重启构建配置后进入真实块级修正。"""
    from serving.server import build_config, parse_args
    path = tmp_path / "runtime_policy.json"
    policy = load_policy()
    path.write_text(json.dumps(policy), encoding="utf-8")
    args = parse_args(["--policy-store", str(path), "--model", "/checkpoint"])
    raw = torch.tensor([[8.0, 7.0, 0.0, 0.0, 0.0]])
    before = build_config(args)
    assert int(decide_block(raw, None, before.policy["runtime"]).state[0]) == 0
    policy["runtime"]["block"]["force_first_nonidle"]["enabled"] = True
    path.write_text(json.dumps(policy), encoding="utf-8")
    after = build_config(args)
    assert int(decide_block(raw, None, after.policy["runtime"]).state[0]) == 1
    assert before.policy["runtime"]["block"]["force_first_nonidle"]["enabled"] is False


def test_online_audio_block_rms_reaches_policy_layer():
    import numpy as np
    from serving.server import BLOCK, Engine, StreamSession

    seen = []
    engine = object.__new__(Engine)
    engine.cfg = SimpleNamespace(max_audio_sec=5.0, device="cpu")
    engine.policy_lock = threading.Lock()
    engine.policy = load_policy()
    engine.policy_revision = 0
    engine.lock = threading.Lock()
    engine.encoder = lambda windows: [[1, 2]]
    engine.audio_table = torch.zeros((4, 3))
    engine.encode_window = lambda window: [1, 2]

    class Stream:
        decoder = SimpleNamespace(_last_decision=None)

        def start_segment(self, at_ms):
            pass

        def push(self, audio_ids, available_ms, *, speaking, rms):
            seen.append(rms)
            raw = torch.tensor([[0.0, 9.0, 0.0, 0.0, 0.0]])
            return torch.tensor([1]), raw, 1, []

        def pop_notices(self):
            return []

    engine.new_stream = lambda on_event, policy: (None, Stream())
    session = StreamSession(engine, "r")
    session.buffer = np.full(BLOCK + 640, 0.1, dtype=np.float32)
    session._push(0, None)
    assert seen == pytest.approx([0.1], abs=1e-6)


def test_incomplete_wait_speak_is_reflected_in_public_five_state():
    from serving.server import Engine
    engine = object.__new__(Engine)
    engine.cfg = SimpleNamespace(device="cpu")
    engine.audio_table = torch.zeros((4, 3))

    class Stream:
        decoder = SimpleNamespace(_last_decision=None)

        def push(self, audio_ids, available_ms, *, speaking, rms):
            return torch.tensor([0]), torch.tensor([[9.0, 0.0, 0.0, 0.0, 0.0]]), 0, []

        def pop_notices(self):
            return [{"kind": "speak", "at_ms": 200, "reason": "incomplete_wait"}]

    record = Engine._push_pair_locked(engine, Stream(), [1, 2], 0, 200, 0.01)
    assert record["state"] == "idle"
    assert record["reported"] == "complete"
    assert record["notices"][0]["reason"] == "incomplete_wait"


def test_manifest_selects_one_or_batch_and_result_paths(tmp_path):
    class Engine:
        def __init__(self):
            self.policy_lock = threading.Lock()
            self.policy = load_policy()
            self.policy_revision = 4
            self.cfg = type("C", (), {"model": "/checkpoint"})()
            self.calls = []

        def run_wav_bytes(self, audio, sample_id, *, policy):
            self.calls.append((sample_id, policy["runtime"]["events"]["hold_ms"]))
            return {"audio_ms": 160, "states": [{"reported": "nonidle"}], "turns": [], "summary": {"state_counts": {"nonidle": 1}, "turn_counts": {}}}

    data = tmp_path / "data"
    data.mkdir()
    (data / "a.wav").write_bytes(b"wav a")
    (data / "b.wav").write_bytes(b"wav b")
    manifest = data / "samples.jsonl"
    manifest.write_text(''.join(json.dumps({"sample_id": sid, "audio_path": f"{sid}.wav"}) + "\n" for sid in ("a", "b")))
    assert len(read_manifest(manifest, data)) == 2
    engine = Engine()
    manager = RunManager(engine, data, tmp_path / "runs")
    first = manager.start("samples.jsonl", sample_id="a", run_id="single")
    second = manager.start("samples.jsonl", run_id="batch")
    for _ in range(100):
        if manager.get_run("single")["status"] == "completed" and manager.get_run("batch")["status"] == "completed":
            break
        time.sleep(0.01)
    assert len(engine.calls) == 3
    assert manager.get_run("single")["selected_samples"] == 1
    assert manager.get_run("batch")["output_state_counts"] == {"nonidle": 2}
    assert (tmp_path / "runs" / "batch" / "states.jsonl").is_file()
    (tmp_path / "runs" / "batch" / "native_metrics.json").write_text('{"native": 0.9}')
    assert manager.get_run("batch")["external_metrics"]["data"] == {"native": 0.9}
    assert manager.get_run("batch")["external_metrics"]["status"] == "external_unverified"
    snapshot = json.loads((tmp_path / "runs" / "batch" / "run_manifest.json").read_text())
    assert snapshot["model_path"] == "/checkpoint"
    assert snapshot["policy"] == engine.policy
    assert snapshot["input_kind"] == "manifest"
    assert first["policy_revision"] == second["policy_revision"] == 4
    stats = json.loads((tmp_path / "runs" / "batch" / "statistics.json").read_text())
    assert stats["status"] == "completed"
    assert stats["model"]["version_label"] == "checkpoint"
    assert stats["policy_snapshot"] == engine.policy
    assert stats["result"]["output_state_counts"] == {"nonidle": 2}
    assert stats["started_at"] and stats["finished_at"]
    assert any(item["path"] == "runtime.score.complete_bias" for item in stats["enabled_strategies"])
    single_stats = json.loads((tmp_path / "runs" / "single" / "statistics.json").read_text())
    assert single_stats["input"]["selected_samples"] == 1
    upload_id = manager.record_single(
        "abc123", "uploaded.wav", engine.policy, engine.policy_revision,
        {"summary": {"state_counts": {"complete": 1}, "turn_counts": {"complete": 1}}},
    )
    upload_stats = json.loads((tmp_path / "runs" / upload_id / "statistics.json").read_text())
    assert upload_stats["input"]["kind"] == "uploaded_wav"
    assert upload_stats["result"]["confirmed_turns"] == 1


def test_wav_folder_runs_all_or_one_and_keeps_distinct_strategy_snapshot(tmp_path):
    class Engine:
        def __init__(self):
            self.policy_lock = threading.Lock()
            self.policy = load_policy()
            self.policy_revision = 1
            self.cfg = SimpleNamespace(model="/model/v1")

        def run_wav_bytes(self, audio, sample_id, *, policy):
            return {"audio_ms": 160, "states": [{"reported": "nonidle"}], "turns": [],
                    "summary": {"state_counts": {"nonidle": 1}, "turn_counts": {}}}

    data = tmp_path / "data"
    wavs = data / "wavs"
    wavs.mkdir(parents=True)
    (wavs / "a.wav").write_bytes(b"a")
    (wavs / "b.WAV").write_bytes(b"b")
    engine = Engine()
    manager = RunManager(engine, data, tmp_path / "runs")
    manager.start(audio_folder="wavs", run_id="v1")
    engine.policy = load_policy()
    engine.policy["runtime"]["block"]["force_first_nonidle"]["enabled"] = True
    engine.policy_revision = 2
    engine.cfg.model = "/model/v2"
    manager.start(audio_folder="wavs", sample_id="b.WAV", run_id="v2")
    for _ in range(100):
        if all(manager.get_run(name)["status"] == "completed" for name in ("v1", "v2")):
            break
        time.sleep(0.01)
    assert manager.get_run("v1")["selected_samples"] == 2
    assert manager.get_run("v2")["selected_samples"] == 1
    old = json.loads((tmp_path / "runs" / "v1" / "run_manifest.json").read_text())
    new = json.loads((tmp_path / "runs" / "v2" / "run_manifest.json").read_text())
    assert old["model_path"] == "/model/v1" and new["model_path"] == "/model/v2"
    assert not old["policy"]["runtime"]["block"]["force_first_nonidle"]["enabled"]
    assert new["policy"]["runtime"]["block"]["force_first_nonidle"]["enabled"]
    v2_stats = json.loads((tmp_path / "runs" / "v2" / "statistics.json").read_text())
    assert v2_stats["model"]["version_label"] == "v2"
    assert any(item["path"] == "runtime.block.force_first_nonidle" for item in v2_stats["enabled_strategies"])
    v1_stats = json.loads((tmp_path / "runs" / "v1" / "statistics.json").read_text())
    assert not any(item["path"] == "runtime.block.force_first_nonidle" for item in v1_stats["enabled_strategies"])


def test_manifest_rejects_paths_outside_data_root(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    external = tmp_path / "secret.wav"
    external.write_bytes(b"x")
    manifest = root / "samples.jsonl"
    manifest.write_text(json.dumps({"sample_id": "x", "audio_path": str(external)}) + "\n")
    with pytest.raises(ValueError, match="within"):
        read_manifest(manifest, root)


def test_policy_save_and_decision_websocket_are_real_routes(tmp_path, monkeypatch):
    """用可控模型替身验证传输、策略版本与时间轴；不声称这是权重推理。"""
    import numpy as np
    from fastapi.testclient import TestClient
    from serving import server

    class FakeEngine:
        def __init__(self, cfg):
            self.cfg = cfg
            self.policy = load_policy()
            self.policy_revision = 0
            self.policy_lock = threading.Lock()
            self.encoder_source = "test-stub"
            self.hold_ms = 0

        def update_policy(self, policy):
            validate_policy(policy)
            self.cfg.policy_store.write_text(json.dumps(policy))
            with self.policy_lock:
                self.policy = policy
                self.policy_revision += 1
                return policy, self.policy_revision

    class FakeSession:
        def __init__(self, engine, request_id):
            self.engine = engine
            self.policy = json.loads(json.dumps(engine.policy))
            self.policy_revision = engine.policy_revision
            self.policy_fingerprint = "fake-fingerprint"
            self.source_samples = 0
            self.states = []
            self.stream = SimpleNamespace(decoder=None)

        def feed(self, pcm):
            self.source_samples += len(pcm)
            if self.source_samples < 3200:
                return []
            raw = torch.tensor([[8.0, 7.0, 0.0, 0.0, 0.0]])
            state_id = int(decide_block(raw, None, self.policy["runtime"]).state[0])
            state = ("idle", "nonidle")[state_id]
            row = {"model_state": "idle", "state": state, "reported": state, "frame_start_ms": 0, "frame_end_ms": 160, "decision_ms": 200}
            self.states.append(row)
            return [(row, [])]

        def finish(self, append_tail=False):
            return [], [], {"summary": {"state_counts": {"nonidle": 1}}}

    monkeypatch.setattr(server, "Engine", FakeEngine)
    monkeypatch.setattr(server, "StreamSession", FakeSession)
    cfg = SimpleNamespace(data_root=tmp_path, results_root=tmp_path / "runs", max_sessions=8,
                          max_audio_sec=10.0, allow_origins=[], policy_store=tmp_path / "inference_policy.json")
    app = server.create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/", follow_redirects=False).headers["location"] == "/config"
        audio = base64.b64encode(np.zeros(1600, dtype="<f4").tobytes()).decode()
        with client.websocket_connect("/v1/decision") as ws:
            ws.receive_json()
            for start in (0, 100):
                ws.send_json({"type": "audio", "session_id": "before", "audio": audio,
                              "chunk_start_ms": start, "chunk_end_ms": start + 100, "client_wall_ms": 10})
            assert ws.receive_json()["output_state"] == "idle"
        original = client.get("/v1/policy").json()["policy"]
        original["runtime"]["block"]["force_first_nonidle"]["enabled"] = True
        saved = client.put("/v1/policy", json=original)
        assert saved.status_code == 200 and saved.json()["revision"] == 1
        assert json.loads(cfg.policy_store.read_text()) == original
        with client.websocket_connect("/v1/decision") as ws:
            assert ws.receive_json()["protocol"] == "semantic-vad-decision/1"
            ws.send_json({"type": "audio", "session_id": "s", "audio": audio, "chunk_start_ms": 100, "chunk_end_ms": 200, "client_wall_ms": 10})
            assert ws.receive_json()["error"] == "bad_audio_clock"
            for start, wall in ((0, 10), (100, 20)):
                ws.send_json({"type": "audio", "session_id": "s", "audio": audio, "chunk_start_ms": start, "chunk_end_ms": start + 100, "client_wall_ms": wall})
            row = ws.receive_json()
            assert row["type"] == "turn_state" and row["policy_revision"] == 1
            assert row["output_state"] == "nonidle"
            assert row["audio_available_client_wall_ms"] == 20
            ws.send_json({"type": "end", "session_id": "s"})
            assert ws.receive_json()["type"] == "done"
