import io
import unittest
import wave
from array import array
from pathlib import Path

from duplex_system.audio import decode_pcm_wav
from duplex_system.bootstrap import build_session
from duplex_system.infrastructure import load_config
from duplex_system.domain.states import SemanticState


ROOT = Path(__file__).resolve().parents[1]


class AudioPipelineTest(unittest.TestCase):
    def test_arbitrary_pcm_packets_form_fixed_frames(self) -> None:
        session = build_session(load_config(ROOT, "mock_full_duplex"))
        packet = array("h", [1000] * 300).tobytes()
        self.assertEqual(session.accept_pcm_s16le(packet), [])
        events = session.accept_pcm_s16le(packet)
        frames = [event for event in events if event.event_type == "audio.frame"]
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].payload["samples"], 512)
        self.assertAlmostEqual(session.snapshot()["audio_time_ms"], 32.0)

    def test_stereo_8khz_wav_is_normalized(self) -> None:
        target = io.BytesIO()
        with wave.open(target, "wb") as writer:
            writer.setnchannels(2)
            writer.setsampwidth(2)
            writer.setframerate(8000)
            writer.writeframes(array("h", [12000, -8000] * 800).tobytes())
        decoded = decode_pcm_wav(target.getvalue(), 16000)
        self.assertEqual(decoded.source_channels, 2)
        self.assertEqual(decoded.target_sample_rate, 16000)
        self.assertEqual(decoded.target_samples, 1600)

    def test_state_event_uses_audio_position(self) -> None:
        session = build_session(load_config(ROOT, "mock_full_duplex"))
        session.accept_pcm_s16le(array("h", [1200] * 512).tobytes())
        events = session.inject_semantic(SemanticState.NONIDLE)
        state = next(event for event in events if event.event_type == "semantic_turn.predicted")
        self.assertEqual(state.audio_time_ms, 32.0)
        self.assertEqual(state.payload["audio_end_ms"], 32.0)
        self.assertEqual(state.payload["model"], "scripted_five_state_mock")
        self.assertEqual(state.payload["state"], "nonidle")
        self.assertIn("score_scope", state.payload)

    def test_invalid_wav_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid_or_unsupported_wav"):
            decode_pcm_wav(b"not a wav")

    def test_explicit_tail_silence_changes_model_input_length(self) -> None:
        session = build_session(load_config(ROOT, "state_only_mock"))
        session.accept_pcm_s16le(array("h", [1000] * 1600).tobytes())
        events = session.finish_audio_input("test", 80)
        tail = next(event for event in events if event.event_type == "audio.tail_silence_added")
        self.assertEqual(tail.payload["source_end_ms"], 100.0)
        self.assertEqual(tail.payload["padded_end_ms"], 180.0)
        self.assertEqual(session.snapshot()["audio_time_ms"], 180.0)
        self.assertEqual(next(event for event in events if event.event_type == "audio.input_ended").payload["audio_end_ms"], 180.0)

        default = build_session(load_config(ROOT, "state_only_mock"))
        default.accept_pcm_s16le(array("h", [1000] * 1600).tobytes())
        unpadded = default.finish_audio_input("test")
        self.assertEqual(default.snapshot()["audio_time_ms"], 100.0)
        self.assertFalse(any(event.event_type == "audio.tail_silence_added" for event in unpadded))
