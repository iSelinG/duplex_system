import json
import tempfile
import unittest
from pathlib import Path

from duplex_system.infrastructure.config import RuntimeConfig, persist_semantic_inference, persist_turn_policy


class ConfigPersistenceTest(unittest.TestCase):
    def test_turn_policy_is_written_to_selected_profile_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policies = root / "config" / "policies"
            policies.mkdir(parents=True)
            (policies / "team_policy.json").write_text('{"complete_grace_period_ms": 0}\n', encoding="utf-8")
            config = RuntimeConfig(
                root=root,
                system={},
                profile={"policies": {"turn": "team_policy"}},
                transport={},
                acoustic_vad={},
                semantic_turn={},
                asr={},
                llm={},
                tts={},
                turn_policy={"complete_grace_period_ms": 0},
            )

            path = persist_turn_policy(config, {"complete_grace_period_ms": 250})

            self.assertEqual(path, "config/policies/team_policy.json")
            self.assertEqual(json.loads((policies / "team_policy.json").read_text(encoding="utf-8")), {"complete_grace_period_ms": 250})
            self.assertEqual(config.turn_policy["complete_grace_period_ms"], 250)

    def test_soulx_inference_switches_are_written_to_selected_component(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            components = root / "config" / "components"
            components.mkdir(parents=True)
            component_path = components / "semantic_soulx.json"
            component_path.write_text(json.dumps({"name": "soulx_local", "inference": {"enable_far_field_filter": True}}), encoding="utf-8")
            config = RuntimeConfig(
                root=root, system={}, profile={"components": {"semantic_turn": "semantic_soulx"}},
                transport={}, acoustic_vad={}, semantic_turn={"name": "soulx_local", "inference": {"enable_far_field_filter": True}},
                asr={}, llm={}, tts={}, turn_policy={},
            )

            path = persist_semantic_inference(config, {"enable_far_field_filter": False})

            self.assertEqual(path, "config/components/semantic_soulx.json")
            saved = json.loads(component_path.read_text(encoding="utf-8"))
            self.assertFalse(saved["inference"]["enable_far_field_filter"])
            self.assertEqual(config.semantic_turn["inference"]["enable_far_field_filter"], False)


if __name__ == "__main__":
    unittest.main()
