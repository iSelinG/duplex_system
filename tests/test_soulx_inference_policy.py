import importlib.util
import unittest
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[2] / "code" / "SoulX-Duplug" / "SoulX-Duplug-main" / "service" / "inference_policy.py"
SPEC = importlib.util.spec_from_file_location("soulx_inference_policy", SOURCE)
POLICY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POLICY)


class SoulXInferencePolicyTest(unittest.TestCase):
    def test_far_field_filter_toggle_changes_first_nonidle_result(self):
        args = (0.01, 0.02, False, "<|user_nonidle|>")
        self.assertTrue(POLICY.should_apply_far_field_filter(True, *args))
        self.assertFalse(POLICY.should_apply_far_field_filter(False, *args))

    def test_boundary_rejudge_toggle_changes_complete_inference_path(self):
        args = ("<|user_nonidle|>", "<|user_idle|>", 0, 3)
        self.assertTrue(POLICY.should_rejudge_boundary(True, *args))
        self.assertFalse(POLICY.should_rejudge_boundary(False, *args))

    def test_incomplete_wait_toggle_changes_wait_state(self):
        self.assertTrue(POLICY.should_wait_after_incomplete(True))
        self.assertFalse(POLICY.should_wait_after_incomplete(False))

    def test_idle_history_reset_toggle_changes_reset_decision(self):
        args = (201, False, False)
        self.assertTrue(POLICY.should_reset_long_idle(True, *args))
        self.assertFalse(POLICY.should_reset_long_idle(False, *args))


if __name__ == "__main__":
    unittest.main()
