import time
import unittest
from pathlib import Path

from duplex_system.bootstrap import build_session
from duplex_system.domain.states import PlaybackState, SemanticState
from duplex_system.infrastructure import load_config


ROOT = Path(__file__).resolve().parents[1]


class SessionApplicationTest(unittest.TestCase):
    def build_fast(self):
        config = load_config(ROOT, "mock_full_duplex")
        config.llm.update({"queued_ms": 1, "first_token_ms": 1, "chunk_ms": 1})
        config.tts.update({"first_chunk_ms": 1, "chunk_duration_ms": 5, "audio_duration_ms": 10})
        return build_session(config)

    def test_semantic_state_does_not_assign_component_states(self) -> None:
        session = self.build_fast()
        session.inject_semantic(SemanticState.NONIDLE)
        snapshot = session.snapshot()
        self.assertEqual(snapshot["semantic_state"], "nonidle")
        self.assertEqual(snapshot["llm_state"], "idle")
        self.assertEqual(snapshot["tts_state"], "idle")

    def test_transcript_reaches_llm_request(self) -> None:
        session = self.build_fast()
        session.inject_transcript("请回答这个问题")
        session.inject_semantic(SemanticState.NONIDLE)
        session.inject_semantic(SemanticState.COMPLETE)
        time.sleep(0.12)
        requested = [event for event in session.events_after(0) if event.event_type == "llm.requested"]
        self.assertEqual(requested[0].payload["prompt"], "请回答这个问题")
        self.assertTrue(any(event.event_type == "tts.audio_chunk" for event in session.events_after(0)))

    def test_no_asr_state_only_profile_runs_without_response(self) -> None:
        config = load_config(ROOT, "state_only_mock")
        session = build_session(config)
        session.inject_semantic(SemanticState.NONIDLE)
        events = session.inject_semantic(SemanticState.COMPLETE)
        commands = [event.payload["command"] for event in events if event.event_type == "command.completed"]
        self.assertEqual(commands, ["commit_user_turn"])
        self.assertEqual(session.snapshot()["transcript"], "")
        self.assertEqual(session.snapshot()["llm_state"], "idle")
        self.assertEqual(session.snapshot()["tts_state"], "idle")

    def test_reply_requires_a_final_transcript(self) -> None:
        session = self.build_fast()
        session.inject_semantic(SemanticState.NONIDLE)
        events = session.inject_semantic(SemanticState.COMPLETE)
        self.assertTrue(any(e.event_type == "response.start_rejected" and e.payload["reason"] == "final_transcript_unavailable" for e in events))
        self.assertFalse(any(e.event_type == "llm.requested" for e in session.events_after(0)))

    def test_late_response_output_is_rejected_after_reset(self) -> None:
        session = self.build_fast()
        session.set_initial_agent_state("speaking")
        old_response = session.snapshot()["response_id"]
        session.reset()
        before = session.snapshot()["last_assistant_text"]
        session.on_response_event("llm", "llm.text_delta", {"text": "旧回答", "delta": "旧回答"}, old_response)
        self.assertEqual(session.snapshot()["last_assistant_text"], before)
        self.assertTrue(any(e.event_type == "response.stale_output_dropped" for e in session.events_after(0)))

    def test_played_history_mode_changes_committed_text_and_next_llm_context(self) -> None:
        session = self.build_fast()
        session.update_policy({"history_commit_mode": "time_ratio"})
        session.set_initial_agent_state("speaking")
        full_text = session.snapshot()["last_assistant_text"]
        response_id = session.snapshot()["response_id"]
        session.report_playback_progress(response_id, 250, 1000)
        session.inject_semantic(SemanticState.NONIDLE)
        self.assertEqual(session.snapshot()["assistant_history"], [full_text[:int(len(full_text) * .25)]])
        self.assertTrue(any(e.event_type == "assistant_history.committed" for e in session.events_after(0)))

        session.response._thread.join(timeout=1)
        session.inject_transcript("下一轮问题")
        session.inject_semantic(SemanticState.COMPLETE)
        time.sleep(0.05)
        requests = [e for e in session.events_after(0) if e.event_type == "llm.requested"]
        self.assertEqual(requests[-1].payload["assistant_history"], session.snapshot()["assistant_history"])

    def test_history_none_mode_skips_and_completed_playback_commits_full(self) -> None:
        session = self.build_fast()
        session.set_initial_agent_state("speaking")
        session.inject_semantic(SemanticState.NONIDLE)
        self.assertEqual(session.snapshot()["assistant_history"], [])
        session.response._thread.join(timeout=1)
        session.reset()
        session.update_policy({"history_commit_mode": "time_ratio"})
        session.set_initial_agent_state("speaking")
        expected = session.snapshot()["last_assistant_text"]
        session.playback_update(PlaybackState.COMPLETED)
        self.assertEqual(session.snapshot()["assistant_history"], [expected])

    def test_session_policy_override_is_visible(self) -> None:
        session = self.build_fast()
        events = session.update_policy({"complete_grace_period_ms": 250, "backchannel_interrupts": True})
        snapshot = session.snapshot()
        self.assertEqual(snapshot["effective_policy"]["complete_grace_period_ms"], 250)
        self.assertEqual(snapshot["policy_sources"]["complete_grace_period_ms"], "session_override")
        self.assertTrue(any(event.event_type == "policy.config_updated" for event in events))

    def test_soulx_profile_rejects_unreachable_system_incomplete_timeout(self) -> None:
        session = self.build_fast()
        session.inference_config_path = "config/components/semantic_soulx_local.json"
        with self.assertRaisesRegex(ValueError, "soulx_service_does_not_expose_incomplete"):
            session.update_policy({"incomplete_timeout_enabled": True})
        self.assertFalse(session.snapshot()["effective_policy"]["incomplete_timeout_enabled"])
        session.semantic_turn.inference_options = {"enable_incomplete_wait": False}
        with self.assertRaisesRegex(ValueError, "soulx_service_does_not_expose_incomplete"):
            session.update_policy({"incomplete_timeout_enabled": True})

        config = load_config(ROOT, "mock_full_duplex")
        config.semantic_turn["name"] = "soulx_local"
        config.turn_policy["incomplete_timeout_enabled"] = True
        with self.assertRaisesRegex(ValueError, "soulx_service_does_not_expose_incomplete"):
            build_session(config)

    def test_initial_agent_speech_can_be_interrupted(self) -> None:
        session = self.build_fast()
        session.set_initial_agent_state("speaking")
        events = session.inject_semantic(SemanticState.NONIDLE)
        self.assertEqual(session.snapshot()["turn_phase"], "interrupted")
        self.assertTrue(any(event.event_type == "policy.decision" and event.payload["policy"] == "barge_in" for event in events))
        self.assertTrue(any(event.event_type == "playback.command" and event.payload["command"] == "stop" for event in events))

    def test_playback_progress_is_forwarded_to_llm_and_rejects_stale_response(self) -> None:
        session = self.build_fast()
        session.set_initial_agent_state("speaking")
        response_id = session.snapshot()["response_id"]
        events = session.report_playback_progress(response_id, 120.0, 640.0)
        progress = session.response.llm.playback_progress
        self.assertEqual(progress.response_id, response_id)
        self.assertEqual(progress.played_ms, 120.0)
        self.assertTrue(any(event.event_type == "playback.progress" and event.payload["llm_received"] for event in events))
        with self.assertRaisesRegex(ValueError, "stale_playback_response"):
            session.report_playback_progress("old-response", 200.0, 640.0)

    def test_backchannel_policy_toggle_changes_system_actions(self) -> None:
        session = self.build_fast()
        session.set_initial_agent_state("speaking")
        unchanged = session.inject_semantic(SemanticState.BACKCHANNEL)
        self.assertFalse(any(event.event_type == "command.completed" for event in unchanged))
        self.assertEqual(session.snapshot()["agent_state"], "speaking")

        session.update_policy({"backchannel_interrupts": True})
        interrupted = session.inject_semantic(SemanticState.BACKCHANNEL)
        completed = [event.payload["command"] for event in interrupted if event.event_type == "command.completed"]
        self.assertEqual(completed, ["cancel_llm", "cancel_tts", "stop_playback"])
        self.assertEqual(session.snapshot()["agent_state"], "listening")
