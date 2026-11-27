"""Decision-level on/off and mode tests for selectable engineering policies."""
import unittest
from duplex_system.domain.states import CommandType, SemanticState, TurnPhase
from duplex_system.domain.turn_engine import TurnEngine, TurnSettings

class StrategyModeTest(unittest.TestCase):
    def test_grace_modes(self):
        for delay in (0, 300):
            with self.subTest(delay=delay):
                e=TurnEngine(TurnSettings(complete_grace_period_ms=delay)); e.handle_semantic(SemanticState.NONIDLE,0)
                d=e.handle_semantic(SemanticState.COMPLETE,.1)
                self.assertEqual(d.next_phase, TurnPhase.RESPONSE_COMMITTED if delay==0 else TurnPhase.COMMIT_PENDING)
                self.assertEqual(any(c.type is CommandType.START_LLM for c in d.commands),delay==0)
    def test_incomplete_timeout_modes(self):
        for enabled in (False,True):
            e=TurnEngine(TurnSettings(incomplete_timeout_enabled=enabled,incomplete_timeout_ms=100)); e.handle_semantic(SemanticState.NONIDLE,0); e.handle_semantic(SemanticState.INCOMPLETE,.01)
            self.assertEqual(e.tick(.12) is not None, enabled)
    def test_complete_guard_modes(self):
        for enabled in (False,True):
            e=TurnEngine(TurnSettings(allow_complete_without_nonidle=enabled)); d=e.handle_semantic(SemanticState.COMPLETE,0)
            self.assertEqual(any(c.type is CommandType.START_LLM for c in d.commands),enabled)
    def test_nonidle_interrupt_modes(self):
        for enabled in (False,True):
            e=TurnEngine(TurnSettings(nonidle_interrupts_response=enabled)); e.phase=TurnPhase.ASSISTANT_SPEAKING; d=e.handle_semantic(SemanticState.NONIDLE,0)
            self.assertEqual(any(c.type is CommandType.STOP_PLAYBACK for c in d.commands),enabled)
    def test_backchannel_interrupt_modes(self):
        for enabled in (False,True):
            e=TurnEngine(TurnSettings(backchannel_interrupts=enabled)); e.phase=TurnPhase.ASSISTANT_SPEAKING; d=e.handle_semantic(SemanticState.BACKCHANNEL,0)
            self.assertEqual(any(c.type is CommandType.STOP_PLAYBACK for c in d.commands),enabled)
    def test_invalid_transition_modes(self):
        for mode,expected in (("diagnose",SemanticState.COMPLETE),("reject",SemanticState.IDLE)):
            e=TurnEngine(TurnSettings(invalid_transition_action=mode)); e.handle_semantic(SemanticState.COMPLETE,0); self.assertEqual(e.semantic_state,expected)
    def test_history_modes(self):
        for mode in ("none","time_ratio"):
            self.assertEqual(TurnSettings().update({"history_commit_mode":mode})["history_commit_mode"],mode)
        with self.assertRaises(ValueError): TurnSettings().update({"history_commit_mode":"played_segments"})
