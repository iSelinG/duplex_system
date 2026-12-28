"""Exercise WebSocket policies on CPU, including both graph step sizes."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from deploy.ws_vad_server import BACKCHANNEL_ID as BC
from deploy.ws_vad_server import COMPLETE_ID as C
from deploy.ws_vad_server import IDLE_ID as IDLE
from deploy.ws_vad_server import INCOMPLETE_ID as I
from deploy.ws_vad_server import NONIDLE_ID as N
from deploy.ws_vad_server import (
    GraphQwenSlot,
    SessionConfig,
    StreamingSemanticVADSession,
    build_app,
)
from soulx_swift.data import STATES


class ScriptedModel(torch.nn.Module):
    def __init__(self, predictions, four=True):
        super().__init__()
        self.config = SimpleNamespace(
            soulx_layout={
                "header_token_ids": [4, 5],
                "state_token_ids": list(range(10, 15)),
            }
        )
        if four:
            self.config.soulx_intent = {"version": 1, "loss_weight": 1.0}
        self.four = four
        self.predictions = iter(predictions)
        self.inputs = []
        self.embedding = torch.nn.Embedding(20, 4)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, **kwargs):
        self.inputs.append(input_ids[0].tolist())
        state, score = next(self.predictions, (IDLE, 0.0))
        logits = torch.zeros((*input_ids.shape, 4 if self.four else 5))
        logits[:, -1, state] = 2
        out = SimpleNamespace(logits=logits, past_key_values=None)
        if self.four:
            out.intent_logits = torch.zeros(input_ids.shape)
            out.intent_logits[:, -1] = score
        return out


class CPUSlot(GraphQwenSlot):
    """Substitute only the NPU execution, keep the production output extraction."""

    def __init__(self, model):
        self.model = model
        self.device = "cpu"
        self.max_cache_len = 256

    def run_step4(self, tokens4):
        assert tokens4.shape == (1, 4)
        return self._last_block(self.model(tokens4))

    def run_step3(self, tokens3, cur_len):
        assert tokens3.shape == (1, 3) and cur_len >= 4
        return self._last_block(self.model(tokens3))


class VAD:
    def reset_states(self):
        pass

    def __call__(self, frame, rate):
        return frame.abs().amax()


def shared_models(predictions, graph=False, four=True):
    model = ScriptedModel(predictions, four).eval()
    return SimpleNamespace(
        state_model=model,
        acquire_graph_slot=lambda: CPUSlot(model) if graph else None,
        release_graph_slot=lambda slot: None,
        max_position_embeddings=256,
        new_silero_vad=VAD,
        encode_window=lambda window: [0, 1],
        map_code_pair=lambda codes: torch.tensor([[6, 7]]),
    )


def stream(shared, **options):
    session = StreamingSemanticVADSession(
        "test", shared, SessionConfig(segment_mode="continuous", **options)
    )
    pcm = np.concatenate((np.ones(480 * 16), np.zeros(2400 * 16))).astype(np.float32)
    events = session.process_pcm(pcm) + session.flush_eof()
    return (
        [e for e in events if e["type"] == "state"],
        [e for e in events if e["type"] == "turn_complete"],
    )


@pytest.mark.parametrize("graph", [False, True])
def test_intent_suppression_precedes_history_and_hold_without_fallback(graph):
    shared = shared_models([(N, 5), (N, 3), (N, -1), (C, -2), (I, 3)], graph)
    states, turns = stream(shared, accept_intent_threshold=0.5, barge_in_threshold=0.8)
    assert turns == []
    assert len(states) > 12
    assert [s["barge_in_eligible"] for s in states[:4]] == [False, True, True, False]
    assert [s["barge_in_candidate"] for s in states[:4]] == [False, True, False, False]
    block = states[3]
    assert block["model_raw_state"] == "complete"
    assert block["raw_state"] == block["reported_state"] == "idle"
    assert block["intent_prob"] == pytest.approx(0.119203, abs=1e-6)
    assert block["intent_suppressed"] and block["pending_deadline_ms"] is None
    assert tuple(block["probs"]) == STATES[:4]
    assert shared.state_model.inputs[4][0] == 10 + IDLE
    assert all(s["fallback_deadline_ms"] is None for s in states)


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize(
    "version,threshold,score", [(1, None, -4), (1, 0.5, 0), (2, None, -4)]
)
def test_intent_accept_keeps_original_hold_and_clock(graph, version, threshold, score):
    shared = shared_models([(N, 0), (N, 0), (N, -4), (C, score)], graph)
    shared.state_model.config.soulx_intent["version"] = version
    states, turns = stream(shared, accept_intent_threshold=threshold, hold_ms=240)
    assert not states[3]["intent_suppressed"]
    assert states[3]["barge_in_candidate"] is None
    assert shared.state_model.inputs[4][0] == 10 + C
    assert len(turns) == 1
    assert turns[0]["available_ms"] == 680 and turns[0]["confirmed_ms"] == 920


@pytest.mark.parametrize("graph", [False, True])
def test_four_state_n_to_idle_has_no_forced_verdict(graph):
    shared = shared_models([(N, 1)] * 4 + [(IDLE, 1)], graph)
    states, turns = stream(shared)
    assert turns == []
    assert states[4]["consec_silent_chunks"] == 2
    assert states[4]["reported_state"] == "idle"
    assert shared.state_model.inputs[5][0] == 10 + IDLE


@pytest.mark.parametrize("graph", [False, True])
def test_legacy_five_state_preserves_backchannel_response_and_guard(graph):
    shared = shared_models([(BC, 0)] + [(N, 0)] * 3 + [(IDLE, 0)], graph, four=False)
    states, _ = stream(shared)
    assert tuple(states[0]["probs"]) == STATES
    assert states[0]["reported_state"] == "backchannel"
    assert "intent_prob" not in states[0]
    assert states[4]["reported_state"] == "incomplete"
    assert shared.state_model.inputs[5][0] == 10 + IDLE


def test_session_config_validation_and_effective_defaults():
    cfg = SessionConfig.from_mapping(
        SessionConfig(), {"accept_intent_threshold": "0.5", "barge_in_threshold": 0.8}
    )
    assert cfg.accept_intent_threshold == 0.5 and cfg.barge_in_threshold == 0.8
    assert (
        SessionConfig.from_mapping(
            cfg, {"accept_intent_threshold": None}
        ).accept_intent_threshold
        is None
    )
    with pytest.raises(ValueError):
        cfg.for_model(shared_models([], four=False).state_model)
    with pytest.raises(ValueError):
        SessionConfig(finalize_mode="allowed").for_model(shared_models([]).state_model)
    for key in ("accept_intent_threshold", "barge_in_threshold"):
        for value in (-0.2, 1.1, float("nan"), True):
            with pytest.raises(ValueError):
                SessionConfig.from_mapping(cfg, {key: value})


def test_websocket_advertises_active_heads_and_validates_reconfiguration():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    shared = shared_models([])
    app = build_app(shared, SessionConfig(), "cpu")
    with TestClient(app).websocket_connect("/ws?accept_intent_threshold=0.4") as ws:
        ready = ws.receive_json()
        assert ready["states"] == list(STATES[:4])
        assert ready["config"]["accept_intent_threshold"] == 0.4
        assert ready["config"]["incomplete_timeout_max_ms"] == 0
        assert ready["config"]["max_silent_nonidle_chunks"] == -1
        ws.send_json({"type": "config", "finalize_mode": "allowed"})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "config", "barge_in_threshold": "0.75"})
        cfg = ws.receive_json()["config"]
        assert cfg["barge_in_threshold"] == 0.75
        assert cfg["finalize_mode"] == "argmax"


def test_v2_public_config_tracks_effective_thresholds_without_pinning_defaults():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    shared = shared_models([])
    shared.state_model.config.soulx_intent["version"] = 2
    app = build_app(shared, SessionConfig(), "cpu")
    with TestClient(app).websocket_connect("/ws?barge_in_threshold=0.8") as ws:
        for value in (0.8, 0.0, None):
            if value != 0.8:
                ws.send_json({"type": "config", "barge_in_threshold": value})
            cfg = ws.receive_json()["config"]
            assert cfg["accept_intent_threshold"] == cfg["barge_in_threshold"] == value


def test_tiny_model_with_preroll_only_flags_second_live_nonidle(monkeypatch):
    from test_swift_woasr import tiny_config

    from soulx_swift.model import SoulXQwen3ForStatePrediction

    config = tiny_config()
    config.soulx_intent = {"version": 1, "loss_weight": 1.0}
    model = SoulXQwen3ForStatePrediction(config).eval()
    original_forward = model.forward

    def forward(**kwargs):
        output = original_forward(**kwargs)
        output.logits[:, -1] = 0.0
        output.logits[:, -1, N] = 1.0
        return output

    monkeypatch.setattr(model, "forward", forward)
    shared = shared_models([])
    shared.state_model = model
    shared.map_code_pair = lambda codes: torch.tensor(
        [config.soulx_layout["audio_token_ids"][:2]]
    )
    session = StreamingSemanticVADSession(
        "preroll", shared, SessionConfig(barge_in_threshold=0.0)
    )
    pcm = np.concatenate((np.zeros(840 * 16), np.ones(480 * 16))).astype(np.float32)
    messages = session.process_pcm(pcm)
    states = [m for m in messages if m["type"] == "state"]
    assert states and states[0]["warmup"]
    assert not any(s["barge_in_candidate"] for s in states if s["warmup"])
    live = [s for s in states if not s["warmup"]]
    assert not live[0]["barge_in_candidate"]
    assert live[1]["barge_in_candidate"] and 0 <= live[1]["intent_prob"] <= 1


@pytest.mark.parametrize("graph", [False, True])
def test_v2_barge_in_first_block_once_until_complete_then_rearm(graph):
    shared = shared_models(
        [
            (N, 2),
            (N, -5),
            (I, -5),
            (IDLE, -5),
            (N, 3),
            (C, -2),
            (IDLE, 4),
            (N, -3),
            (N, 2),
        ],
        graph,
    )
    shared.state_model.config.soulx_intent["version"] = 2
    states, turns = stream(
        shared, barge_in_threshold=0.8, accept_intent_threshold=0.95, hold_ms=120
    )
    assert len(turns) == 1
    assert not states[5]["intent_suppressed"]
    assert shared.state_model.inputs[6][0] == 10 + C
    assert [i for i, s in enumerate(states) if s["barge_in_candidate"]] == [0, 8]
    assert [s["barge_in_active"] for s in states[:9]] == [True] * 6 + [
        False,
        False,
        True,
    ]
    assert states[0]["barge_in_eligible"] and not states[1]["barge_in_eligible"]
    assert states[0]["available_ms"] == 200


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("key", ["barge_in_threshold", "accept_intent_threshold"])
def test_v2_single_threshold_applies_to_both_acquisition_and_reply(graph, key):
    shared = shared_models(
        [(N, -4), (I, 4), (IDLE, -4), (C, -4), (IDLE, 4), (N, -4), (C, -4)],
        graph,
    )
    shared.state_model.config.soulx_intent["version"] = 2
    states, turns = stream(shared, hold_ms=120, **{key: 0.8})
    assert [i for i, s in enumerate(states) if s["barge_in_candidate"]] == [1]
    assert [s["barge_in_active"] for s in states[:7]] == [
        False,
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert [t["block_index"] for t in turns] == [3]
    assert shared.state_model.inputs[4][0] == 10 + C
    assert states[6]["intent_suppressed"] and states[6]["raw_state_id"] == IDLE
    assert shared.state_model.inputs[7][0] == 10 + IDLE


@pytest.mark.parametrize("graph", [False, True])
def test_v2_short_answer_first_acquires_at_complete_once(graph):
    # P(intent)=0.5 misses the speech threshold and meets the C threshold.
    # Repeated C spans both sides of the confirmation deadline.
    shared = shared_models(
        [(IDLE, 4), (IDLE, 4), (N, 0), (C, 0), (C, -4), (C, 4)], graph
    )
    shared.state_model.config.soulx_intent["version"] = 2
    states, turns = stream(
        shared, barge_in_threshold=0.8, accept_intent_threshold=0.5, hold_ms=240
    )
    assert [i for i, s in enumerate(states) if s["barge_in_candidate"]] == [3]
    assert states[3]["barge_in_eligible"] and states[3]["barge_in_active"]
    assert shared.state_model.inputs[4][0] == 10 + C
    assert len(turns) == 1
    assert turns[0]["available_ms"] == 680 and turns[0]["confirmed_ms"] == 920


@pytest.mark.parametrize("graph", [False, True])
def test_v2_cancelled_first_acquisition_on_c_restores_floor(graph):
    # Block 1 is still voiced. Cancelling its hold must preserve ownership.
    shared = shared_models([(N, -4), (C, 4), (N, 4), (C, -4)], graph)
    shared.state_model.config.soulx_intent["version"] = 2
    states, turns = stream(shared, barge_in_threshold=0.8, hold_ms=240)
    assert [i for i, s in enumerate(states) if s["barge_in_candidate"]] == [1]
    assert all(s["barge_in_active"] for s in states[1:4])
    assert [t["block_index"] for t in turns] == [3]


@pytest.mark.parametrize("version", [1, 2])
def test_preroll_never_acquires_the_floor(version):
    shared = shared_models([(N, 4)] * 15)
    shared.state_model.config.soulx_intent["version"] = version
    session = StreamingSemanticVADSession(
        "preroll", shared, SessionConfig(barge_in_threshold=0.8)
    )
    pcm = np.concatenate((np.zeros(840 * 16), np.ones(480 * 16))).astype(np.float32)
    states = [s for s in session.process_pcm(pcm) if s["type"] == "state"]
    live = [s for s in states if not s["warmup"]]
    assert len(live) < len(states)
    assert not any(s["barge_in_candidate"] for s in states if s["warmup"])
    assert live[0]["barge_in_candidate"] == (version == 2)
    if version == 2:
        assert all(s["barge_in_active"] for s in live)
        assert not any(s["barge_in_candidate"] for s in live[1:])
