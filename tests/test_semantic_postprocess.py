"""验证模型输出到对外五态的修正、开关和对话消费边界。"""

import unittest
from dataclasses import replace
from pathlib import Path

from duplex_system.bootstrap import build_session
from duplex_system.domain.messages import StateStep
from duplex_system.domain.semantic_postprocess import SemanticPostprocessSettings, SemanticVadPostprocessor
from duplex_system.domain.states import SemanticState
from duplex_system.infrastructure import load_config
from duplex_system.infrastructure.config import public_config


ROOT = Path(__file__).resolve().parents[1]


def step(state, *, service=None, probability=0.8, model="soulx_local"):
    probabilities = {item.value: (1 - probability) / 4 for item in SemanticState}
    probabilities[state.value] = probability
    return StateStep(
        raw_state=state.value, state=state, probabilities=probabilities,
        model_time_ms=1, audio_end_ms=160, model_name=model, model_version="test",
        score_scope="five_state_candidates",
        native_details={"service_state": service} if service else None,
    )


class SemanticPostprocessTest(unittest.TestCase):
    def test_soulx_service_alignment_can_be_enabled_or_disabled(self):
        raw = step(SemanticState.NONIDLE, service="idle")
        on = SemanticVadPostprocessor(SemanticPostprocessSettings()).process(raw)
        off = SemanticVadPostprocessor(SemanticPostprocessSettings(soulx_service_alignment=False)).process(raw)
        self.assertEqual(on.state, SemanticState.IDLE)
        self.assertEqual(off.state, SemanticState.NONIDLE)
        self.assertEqual(on.model_state, SemanticState.NONIDLE)
        self.assertEqual(on.reasons, ("soulx_service_suppressed",))

    def test_soulx_timeout_endpoint_is_exposed_as_complete_five_state(self):
        raw = step(SemanticState.IDLE, service="speak", probability=.95)
        output = SemanticVadPostprocessor(SemanticPostprocessSettings(complete_min_probability=.9)).process(raw)
        self.assertEqual(output.state, SemanticState.COMPLETE)
        self.assertEqual(output.model_state, SemanticState.IDLE)
        self.assertIn("soulx_service_endpoint", output.reasons)

    def test_threshold_on_off_and_previous_state_fallback(self):
        raw = step(SemanticState.COMPLETE, probability=.4, model="other")
        off = SemanticVadPostprocessor(SemanticPostprocessSettings()).process(raw)
        self.assertEqual(off.state, SemanticState.COMPLETE)
        processor = SemanticVadPostprocessor(SemanticPostprocessSettings(complete_min_probability=.6))
        self.assertEqual(processor.process(raw).state, SemanticState.IDLE)
        processor.process(step(SemanticState.NONIDLE, model="other"))
        self.assertEqual(processor.process(raw).state, SemanticState.NONIDLE)

    def test_idle_threshold_prevents_weak_idle_during_speech(self):
        processor = SemanticVadPostprocessor(SemanticPostprocessSettings(idle_min_probability=.7))
        processor.process(step(SemanticState.NONIDLE, model="other"))
        weak_idle = step(SemanticState.IDLE, probability=.4, model="other")
        output = processor.process(weak_idle)
        self.assertEqual(output.state, SemanticState.NONIDLE)
        self.assertIn("confidence_threshold", output.reasons)

    def test_each_probability_threshold_changes_only_its_target_state(self):
        cases = (
            (SemanticState.NONIDLE, "nonidle_min_probability", SemanticState.IDLE),
            (SemanticState.INCOMPLETE, "incomplete_min_probability", SemanticState.NONIDLE),
            (SemanticState.BACKCHANNEL, "backchannel_min_probability", SemanticState.IDLE),
        )
        for source, field, expected in cases:
            with self.subTest(field=field):
                raw = step(source, probability=.4, model="other")
                off = SemanticVadPostprocessor(SemanticPostprocessSettings())
                self.assertEqual(off.process(raw).state, source)
                on = SemanticVadPostprocessor(SemanticPostprocessSettings.from_dict({field: .7}))
                if source is SemanticState.INCOMPLETE:
                    on.process(step(SemanticState.NONIDLE, model="other"))
                self.assertEqual(on.process(raw).state, expected)

    def test_threshold_without_comparable_scores_is_diagnostic_only(self):
        raw = replace(step(SemanticState.NONIDLE), probabilities={}, score_scope="unavailable")
        output = SemanticVadPostprocessor(SemanticPostprocessSettings(nonidle_min_probability=.8)).process(raw)
        self.assertEqual(output.state, SemanticState.NONIDLE)
        self.assertEqual(output.reasons, ("confidence_unavailable",))

    def test_invalid_config_rejected(self):
        for values in ({"unknown": True}, {"complete_min_probability": 2}, {"complete_min_probability": True},
                       {"legal_transition_mode": "reject"}, {"nonidle_confirm_steps": 0}):
            with self.assertRaises(ValueError):
                SemanticPostprocessSettings.from_dict(values)

    def test_legal_transition_mode_on_off(self):
        raw = step(SemanticState.COMPLETE, model="other")
        self.assertEqual(SemanticVadPostprocessor(SemanticPostprocessSettings()).process(raw).state, SemanticState.COMPLETE)
        guarded = SemanticVadPostprocessor(SemanticPostprocessSettings(legal_transition_mode="hold_previous"))
        self.assertEqual(guarded.process(raw).state, SemanticState.IDLE)
        self.assertEqual(guarded.process(raw).reasons, ("illegal_transition_held",))

    def test_nonidle_confirmation_on_off_and_reset(self):
        raw = step(SemanticState.NONIDLE, model="other")
        self.assertEqual(SemanticVadPostprocessor(SemanticPostprocessSettings()).process(raw).state, SemanticState.NONIDLE)
        confirmed = SemanticVadPostprocessor(SemanticPostprocessSettings(nonidle_confirm_steps=2))
        self.assertEqual(confirmed.process(raw).state, SemanticState.IDLE)
        self.assertEqual(confirmed.process(raw).state, SemanticState.NONIDLE)
        confirmed.reset()
        self.assertEqual(confirmed.process(raw).state, SemanticState.IDLE)

    def test_dialogue_consumes_public_state_and_preserves_raw_event(self):
        config = load_config(ROOT, "mock_full_duplex")
        config.profile["response_enabled"] = False
        config.semantic_postprocess = {"complete_min_probability": .9}
        session = build_session(config)
        session.inject_semantic(SemanticState.NONIDLE)
        events = session.inject_semantic(SemanticState.COMPLETE, confidence=.4)
        raw = next(e for e in events if e.event_type == "semantic_turn.predicted")
        public = next(e for e in events if e.event_type == "semantic_vad.output")
        self.assertEqual(raw.payload["state"], "complete")
        self.assertEqual(public.payload["state"], "nonidle")
        self.assertEqual(session.snapshot()["semantic_state"], "nonidle")
        self.assertFalse(any(e.event_type == "command.completed" and e.payload.get("command") == "start_llm" for e in events))

    def test_profile_loads_postprocess_config_for_ui_and_session(self):
        config = load_config(ROOT, "state_only_mock")
        self.assertEqual(config.semantic_postprocess["legal_transition_mode"], "off")
        self.assertEqual(public_config(config)["semantic_postprocess"], config.semantic_postprocess)
        session = build_session(config)
        self.assertEqual(session.snapshot()["semantic_postprocess"], config.semantic_postprocess)


if __name__ == "__main__":
    unittest.main()
