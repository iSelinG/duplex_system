"""Acceptance scenarios derived from SoulX-Duplug's five-state dialogue figure.

These test system decisions with injected states, not checkpoint prediction accuracy.
The pictured user audio and exact state sequence remain model-level acceptance work.
"""

import unittest

from duplex_system.domain.states import CommandType, SemanticState, TurnPhase
from duplex_system.domain.turn_engine import TurnEngine, TurnSettings


def commands(decision):
    return {item.type for item in decision.commands}


class PaperFigureScenarioTest(unittest.TestCase):
    def test_turn_take_after_first_complete(self):
        engine = TurnEngine(TurnSettings())
        engine.handle_semantic(SemanticState.NONIDLE, 0.0)
        engine.handle_semantic(SemanticState.NONIDLE, 0.16)
        decision = engine.handle_semantic(SemanticState.COMPLETE, 0.32)
        self.assertIn(CommandType.START_LLM, commands(decision))
        self.assertEqual(decision.next_phase, TurnPhase.RESPONSE_COMMITTED)

    def test_noise_and_backchannel_do_not_interrupt_assistant(self):
        engine = TurnEngine(TurnSettings(backchannel_interrupts=False))
        engine.phase = TurnPhase.ASSISTANT_SPEAKING
        for state in (SemanticState.IDLE, SemanticState.BACKCHANNEL, SemanticState.IDLE):
            decision = engine.handle_semantic(state, 0.0)
            self.assertFalse(commands(decision))
            self.assertEqual(engine.phase, TurnPhase.ASSISTANT_SPEAKING)

    def test_user_barge_in_stops_active_response_once(self):
        engine = TurnEngine(TurnSettings())
        engine.phase = TurnPhase.ASSISTANT_SPEAKING
        first = engine.handle_semantic(SemanticState.NONIDLE, 0.0)
        self.assertEqual(commands(first), {CommandType.CANCEL_LLM, CommandType.CANCEL_TTS, CommandType.STOP_PLAYBACK})
        second = engine.handle_semantic(SemanticState.NONIDLE, 0.16)
        self.assertFalse(commands(second))

    def test_incomplete_waits_and_continuation_can_complete(self):
        engine = TurnEngine(TurnSettings(incomplete_timeout_enabled=False))
        engine.handle_semantic(SemanticState.NONIDLE, 0.0)
        wait = engine.handle_semantic(SemanticState.INCOMPLETE, 0.16)
        self.assertNotIn(CommandType.START_LLM, commands(wait))
        self.assertIsNone(engine.tick(10.0))
        engine.handle_semantic(SemanticState.IDLE, 10.1)
        engine.handle_semantic(SemanticState.NONIDLE, 10.2)
        complete = engine.handle_semantic(SemanticState.COMPLETE, 10.3)
        self.assertIn(CommandType.START_LLM, commands(complete))


if __name__ == "__main__":
    unittest.main()
