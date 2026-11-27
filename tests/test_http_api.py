import io
import json
import threading
import unittest
import wave
from array import array
from http.client import HTTPConnection
from pathlib import Path

from duplex_system.infrastructure import load_config
from duplex_system.transport.http_server import DuplexHttpServer, RequestHandler


ROOT = Path(__file__).resolve().parents[1]


class HttpApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = DuplexHttpServer(("127.0.0.1", 0), RequestHandler, load_config(ROOT, "mock_full_duplex"), ROOT / "web")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.connection = HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=3)

    def tearDown(self) -> None:
        self.connection.close()
        self.server.shutdown()
        self.server.server_close()

    def request(self, method, path, body=b"", headers=None):
        self.connection.request(method, path, body=body, headers=headers or {})
        response = self.connection.getresponse()
        return response.status, json.loads(response.read())

    def create(self):
        status, result = self.request("POST", "/api/sessions")
        self.assertEqual(status, 201)
        return result["snapshot"]["session_id"]

    def test_transcript_semantic_and_policy(self) -> None:
        session_id = self.create()
        body = json.dumps({"text": "HTTP 用户文本"}).encode()
        status, result = self.request("POST", f"/api/sessions/{session_id}/debug/transcript", body, {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertEqual(result["snapshot"]["transcript"], "HTTP 用户文本")

        body = json.dumps({"complete_grace_period_ms": 123}).encode()
        status, result = self.request("POST", f"/api/sessions/{session_id}/policy", body, {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertEqual(result["snapshot"]["effective_policy"]["complete_grace_period_ms"], 123)

    def test_upload_wav(self) -> None:
        session_id = self.create()
        output = io.BytesIO()
        with wave.open(output, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(8000)
            writer.writeframes(array("h", [12000] * 800).tobytes())
        status, result = self.request(
            "POST", f"/api/sessions/{session_id}/audio/wav", output.getvalue(),
            {"Content-Type": "audio/wav", "X-Audio-Filename": "sample.wav"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(any(item["event_type"] == "audio.wav_decoded" for item in result["events"]))
        self.assertTrue(any(item["event_type"] == "audio.input_ended" for item in result["events"]))
        chunks = [item for item in result["events"] if item["event_type"] == "audio.frame"]
        self.assertTrue(chunks)
        self.assertGreater(chunks[0]["payload"]["end_ms"], chunks[0]["payload"]["start_ms"])
        self.assertEqual(chunks[-1]["payload"]["end_ms"], 100.0)
        self.assertEqual(result["snapshot"]["audio_time_ms"], 100.0)

    def test_initial_agent_speaking_and_audio_end(self) -> None:
        body = json.dumps({"initial_agent_state": "speaking"}).encode()
        status, result = self.request("POST", "/api/sessions", body, {"Content-Type": "application/json"})
        self.assertEqual(status, 201)
        self.assertEqual(result["snapshot"]["turn_phase"], "assistant_speaking")
        self.assertEqual(result["snapshot"]["agent_state"], "speaking")
        self.assertTrue(any(item["event_type"] == "agent.state_changed" and item["payload"].get("state") == "speaking" for item in result["events"]))
        self.assertTrue(any(item["event_type"] == "agent.mock_reply" for item in result["events"]))
        session_id = result["snapshot"]["session_id"]
        status, result = self.request("POST", f"/api/sessions/{session_id}/audio/end")
        self.assertEqual(status, 200)
        self.assertTrue(result["snapshot"]["audio_input_ended"])
        status, _ = self.request("POST", f"/api/sessions/{session_id}/audio", b"\x00\x00")
        self.assertEqual(status, 400)

    def test_audio_end_can_append_configured_silence(self) -> None:
        session_id = self.create()
        status, _ = self.request("POST", f"/api/sessions/{session_id}/audio", array("h", [1200] * 1600).tobytes())
        self.assertEqual(status, 200)
        status, result = self.request(
            "POST", f"/api/sessions/{session_id}/audio/end",
            json.dumps({"tail_silence_ms": 80}).encode(), {"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["snapshot"]["audio_time_ms"], 180.0)
        tail = next(event for event in result["events"] if event["event_type"] == "audio.tail_silence_added")
        self.assertEqual(tail["payload"]["source_end_ms"], 100.0)
        self.assertEqual(tail["payload"]["padded_end_ms"], 180.0)

    def test_default_agent_state_is_listening_without_response(self) -> None:
        session_id = self.create()
        status, result = self.request("GET", f"/api/sessions/{session_id}/events?after=0")
        self.assertEqual(status, 200)
        self.assertEqual(result["snapshot"]["initial_agent_state"], "listening")
        self.assertEqual(result["snapshot"]["agent_state"], "listening")
        self.assertEqual(result["snapshot"]["llm_state"], "idle")
        self.assertEqual(result["snapshot"]["tts_state"], "idle")
        self.assertFalse(any(item["event_type"] == "agent.mock_reply" for item in result["events"]))

    def test_playback_progress_endpoint_forwards_to_llm(self) -> None:
        body = json.dumps({"initial_agent_state": "speaking"}).encode()
        status, created = self.request("POST", "/api/sessions", body, {"Content-Type": "application/json"})
        self.assertEqual(status, 201)
        session_id = created["snapshot"]["session_id"]
        progress = json.dumps({
            "response_id": created["snapshot"]["response_id"],
            "played_ms": 125,
            "total_ms": 640,
            "is_final": False,
        }).encode()
        status, result = self.request("POST", f"/api/sessions/{session_id}/playback/progress", progress, {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        event = next(item for item in result["events"] if item["event_type"] == "playback.progress")
        self.assertEqual(event["payload"]["played_ms"], 125.0)
        self.assertTrue(event["payload"]["llm_received"])

    def test_strategy_catalog_is_complete(self) -> None:
        status, result = self.request("GET", "/api/strategies")
        self.assertEqual(status, 200)
        self.assertEqual(len(result), 36)
        self.assertEqual({row["id"] for row in result}, {f"I{i:02}" for i in range(1,21)} | {f"E{i:02}" for i in range(1,9)} | {f"P{i:02}" for i in range(1,9)})

    def test_profile_can_be_selected_per_session(self) -> None:
        body = json.dumps({"profile": "state_only_mock", "initial_agent_state": "listening"}).encode()
        status, result = self.request("POST", "/api/sessions", body, {"Content-Type": "application/json"})
        self.assertEqual(status, 201)
        self.assertEqual(result["snapshot"]["profile"], "state_only_mock")
        self.assertEqual(result["snapshot"]["components"]["asr"], "no_transcript")
        self.assertEqual(result["snapshot"]["llm_state"], "idle")

    def test_unknown_profile_is_rejected(self) -> None:
        body = json.dumps({"profile": "does_not_exist"}).encode()
        status, result = self.request("POST", "/api/sessions", body, {"Content-Type": "application/json"})
        self.assertEqual(status, 400)
        self.assertIn("does_not_exist", result["error"])
