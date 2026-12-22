"""Unit tests for the 2-chunk silent nonidle FSM guard in deploy/ws_vad_server.py."""

import math
import unittest

try:
    import torch
    from deploy.ws_vad_server import (
        BACKCHANNEL_ID,
        COMPLETE_ID,
        IDLE_ID,
        INCOMPLETE_ID,
        NONIDLE_ID,
        SessionConfig,
        apply_silent_nonidle_guard,
    )
    HAS_SERVER_DEPS = True
except ImportError:
    HAS_SERVER_DEPS = False


def _logits_from_probs(p_idle, p_ni, p_c, p_inc, p_bc):
    probs = [max(p, 1e-9) for p in (p_idle, p_ni, p_c, p_inc, p_bc)]
    return torch.tensor([[math.log(p) for p in probs]], dtype=torch.float32)


@unittest.skipUnless(HAS_SERVER_DEPS, "Serving dependencies (fastapi/glm_speech_tokenizer) not installed")
class TestSilentNonidleGuard(unittest.TestCase):
    def test_first_silent_chunk_passes_through_nonidle(self):
        raw = _logits_from_probs(0.0002, 0.5464, 0.3314, 0.1219, 0.0001)
        prev = torch.tensor([NONIDLE_ID])
        chosen = torch.tensor([NONIDLE_ID])
        out, coerced = apply_silent_nonidle_guard(
            raw, prev, chosen, forbid_nonidle=False, silent_complete_min_prob=0.05
        )
        self.assertEqual(int(out.item()), NONIDLE_ID)
        self.assertFalse(coerced)

    def test_second_silent_chunk_after_nonidle_picks_complete_when_c_gt_inc(self):
        # Exact turn-2 b=45 distribution: ni=0.5464, c=0.3314, inc=0.1219
        raw = _logits_from_probs(0.0002, 0.5464, 0.3314, 0.1219, 0.0001)
        prev = torch.tensor([NONIDLE_ID])
        chosen = torch.tensor([NONIDLE_ID])
        out, coerced = apply_silent_nonidle_guard(
            raw, prev, chosen, forbid_nonidle=True, silent_complete_min_prob=0.05
        )
        self.assertEqual(int(out.item()), COMPLETE_ID)
        self.assertTrue(coerced)

    def test_second_silent_chunk_after_nonidle_picks_incomplete_when_inc_gt_c(self):
        # Exact incomplete_renzao_45 distribution: ni=0.8916, c=0.0144, inc=0.0940
        raw = _logits_from_probs(0.0001, 0.8916, 0.0144, 0.0940, 0.0001)
        prev = torch.tensor([NONIDLE_ID])
        chosen = torch.tensor([NONIDLE_ID])
        out, coerced = apply_silent_nonidle_guard(
            raw, prev, chosen, forbid_nonidle=True, silent_complete_min_prob=0.05
        )
        self.assertEqual(int(out.item()), INCOMPLETE_ID)
        self.assertTrue(coerced)

    def test_noise_floor_prevents_sub_1pct_complete_false_interrupt(self):
        # Noise-floor distribution: ni=0.9851, c=0.0097, inc=0.0052
        raw = _logits_from_probs(0.0001, 0.9851, 0.0097, 0.0052, 0.0001)
        prev = torch.tensor([NONIDLE_ID])
        chosen = torch.tensor([NONIDLE_ID])
        out, coerced = apply_silent_nonidle_guard(
            raw, prev, chosen, forbid_nonidle=True, silent_complete_min_prob=0.05
        )
        self.assertEqual(int(out.item()), INCOMPLETE_ID)
        self.assertTrue(coerced)

    def test_second_silent_chunk_after_nonidle_restricts_strictly_to_2_classes(self):
        # Even if idle or backchannel logit were larger than complete/incomplete,
        # prev == nonidle strictly restricts silent exit to {complete, incomplete}.
        raw = _logits_from_probs(0.30, 0.50, 0.08, 0.10, 0.02)
        prev = torch.tensor([NONIDLE_ID])
        chosen = torch.tensor([NONIDLE_ID])
        out, coerced = apply_silent_nonidle_guard(
            raw, prev, chosen, forbid_nonidle=True, silent_complete_min_prob=0.05
        )
        self.assertEqual(int(out.item()), INCOMPLETE_ID)
        self.assertTrue(coerced)

    def test_second_silent_chunk_after_incomplete_or_idle_coerces_nonidle_to_idle(self):
        # Exact incomplete_real_049 bug: prev=incomplete, ni=0.7977, id=0.2017
        raw = _logits_from_probs(0.2017, 0.7977, 0.0001, 0.0002, 0.0003)
        for p_id in (-1, IDLE_ID, COMPLETE_ID, INCOMPLETE_ID, BACKCHANNEL_ID):
            prev = torch.tensor([p_id])
            chosen = torch.tensor([NONIDLE_ID])
            out, coerced = apply_silent_nonidle_guard(
                raw, prev, chosen, forbid_nonidle=True, silent_complete_min_prob=0.05
            )
            self.assertEqual(int(out.item()), IDLE_ID)
            self.assertTrue(coerced)
            # Also block delayed model_raw=complete after outer state already left nonidle
            out_c, coerced_c = apply_silent_nonidle_guard(
                raw, prev, torch.tensor([COMPLETE_ID]), forbid_nonidle=True, silent_complete_min_prob=0.05
            )
            self.assertEqual(int(out_c.item()), IDLE_ID)
            self.assertFalse(coerced_c)

    def test_session_config_parsing_and_bounds(self):
        base = SessionConfig()
        self.assertEqual(base.hold_ms, 120)
        self.assertEqual(base.incomplete_timeout_max_ms, 1500)
        self.assertEqual(base.max_silent_nonidle_chunks, 1)
        self.assertAlmostEqual(base.silent_complete_min_prob, 0.05)

        cfg = SessionConfig.from_mapping(
            base,
            {"max_silent_nonidle_chunks": "-1", "silent_complete_min_prob": "0.10"},
        )
        self.assertEqual(cfg.max_silent_nonidle_chunks, -1)
        self.assertAlmostEqual(cfg.silent_complete_min_prob, 0.10)

        with self.assertRaises(ValueError):
            SessionConfig(max_silent_nonidle_chunks=-2)
        with self.assertRaises(ValueError):
            SessionConfig(silent_complete_min_prob=1.5)


if __name__ == "__main__":
    unittest.main()
