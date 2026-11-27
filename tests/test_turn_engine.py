import unittest

from duplex_system.domain.states import CommandType, SemanticState, TurnPhase
from duplex_system.domain.turn_engine import TurnEngine, TurnSettings


class TurnEngineTest(unittest.TestCase):
    def test_complete_grace_can_resume_or_commit(self) -> None:
        engine = TurnEngine(TurnSettings(complete_grace_period_ms=300))
        engine.handle_semantic(SemanticState.NONIDLE, 0.0)
        decision = engine.handle_semantic(SemanticState.COMPLETE, 0.1)
        self.assertEqual(decision.next_phase, TurnPhase.COMMIT_PENDING)
        self.assertEqual(decision.commands, ())
        decision = engine.handle_semantic(SemanticState.NONIDLE, 0.2)
        self.assertEqual(decision.next_phase, TurnPhase.USER_SPEAKING)

        engine.handle_semantic(SemanticState.COMPLETE, 1.0)
        committed = engine.tick(1.31)
        self.assertEqual(committed.next_phase, TurnPhase.RESPONSE_COMMITTED)
        self.assertIn(CommandType.START_LLM, [item.type for item in committed.commands])

    def test_incomplete_timeout_commits_with_fallback(self) -> None:
        engine = TurnEngine(TurnSettings(incomplete_timeout_enabled=True, incomplete_timeout_ms=100))
        engine.handle_semantic(SemanticState.NONIDLE, 0.0)
        engine.handle_semantic(SemanticState.INCOMPLETE, 0.01)
        decision = engine.tick(0.12)
        self.assertEqual(decision.reason, "deadline_elapsed")
        self.assertIn(CommandType.START_LLM, [item.type for item in decision.commands])

    def test_incomplete_timeout_can_be_disabled_to_wait_for_model_endpoint(self) -> None:
        engine = TurnEngine(TurnSettings(incomplete_timeout_enabled=False, incomplete_timeout_ms=10))
        engine.handle_semantic(SemanticState.NONIDLE, 0.0)
        decision = engine.handle_semantic(SemanticState.INCOMPLETE, 0.01)
        self.assertEqual(decision.next_phase, TurnPhase.WAITING_CONTINUATION)
        self.assertIsNone(engine.tick(100.0))
        self.assertEqual(engine.phase, TurnPhase.WAITING_CONTINUATION)

    def test_nonidle_interrupts_active_response(self) -> None:
        engine = TurnEngine(TurnSettings())
        engine.handle_semantic(SemanticState.NONIDLE, 0.0)
        engine.handle_semantic(SemanticState.COMPLETE, 0.1)
        decision = engine.handle_semantic(SemanticState.NONIDLE, 0.2)
        self.assertEqual(decision.next_phase, TurnPhase.INTERRUPTED)
        self.assertEqual(
            {item.type for item in decision.commands},
            {CommandType.CANCEL_LLM, CommandType.CANCEL_TTS, CommandType.STOP_PLAYBACK},
        )

    def test_nonidle_interrupt_can_be_disabled(self) -> None:
        engine = TurnEngine(TurnSettings(nonidle_interrupts_response=False))
        engine.handle_semantic(SemanticState.NONIDLE, 0.0)
        engine.handle_semantic(SemanticState.COMPLETE, 0.1)
        decision = engine.handle_semantic(SemanticState.NONIDLE, 0.2)
        self.assertEqual(decision.commands, ())
        self.assertEqual(decision.next_phase, TurnPhase.USER_SPEAKING)

    def test_complete_without_nonidle_is_configurable(self) -> None:
        guarded = TurnEngine(TurnSettings(allow_complete_without_nonidle=False))
        ignored = guarded.handle_semantic(SemanticState.COMPLETE, 0.0)
        self.assertEqual(ignored.commands, ())
        self.assertEqual(ignored.reason, "complete_without_nonidle_ignored")

        allowed = TurnEngine(TurnSettings(allow_complete_without_nonidle=True))
        accepted = allowed.handle_semantic(SemanticState.COMPLETE, 0.0)
        self.assertEqual(
            [command.type for command in accepted.commands],
            [CommandType.COMMIT_USER_TURN, CommandType.START_LLM],
        )

    def test_invalid_transition_diagnose_keeps_running_branch_and_marks_invalid(self) -> None:
        engine = TurnEngine(TurnSettings(invalid_transition_action="diagnose"))
        decision = engine.handle_semantic(SemanticState.COMPLETE, 0.0)
        self.assertFalse(decision.transition_valid)
        self.assertEqual(decision.reason, "complete_without_nonidle_ignored")
        self.assertEqual(decision.commands, ())
        self.assertEqual(engine.semantic_state, SemanticState.COMPLETE)

    def test_backchannel_default_does_not_interrupt(self) -> None:
        engine = TurnEngine(TurnSettings(backchannel_interrupts=False))
        engine.phase = TurnPhase.ASSISTANT_SPEAKING
        decision = engine.handle_semantic(SemanticState.BACKCHANNEL, 0.0)
        self.assertEqual(decision.commands, ())
        self.assertEqual(engine.phase, TurnPhase.ASSISTANT_SPEAKING)

    def test_invalid_transition_can_be_rejected(self) -> None:
        engine = TurnEngine(TurnSettings(invalid_transition_action="reject", allow_complete_without_nonidle=True))
        decision = engine.handle_semantic(SemanticState.COMPLETE, 0.0)
        self.assertFalse(decision.transition_valid)
        self.assertEqual(decision.reason, "rejected")
        self.assertEqual(engine.phase, TurnPhase.LISTENING)
