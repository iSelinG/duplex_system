import hashlib
import json
import wave

import numpy as np
import pytest

from soulx_swift.encode_glm import AHEAD, BLOCK, HISTORY, block_window, convert


def test_window_cutoff_and_exact_samples():
    pcm = np.arange(9 * BLOCK, dtype=np.float32)
    start = 7 * BLOCK
    a = block_window(pcm, start)
    assert np.array_equal(a, pcm[start - HISTORY : start + BLOCK + AHEAD])
    pcm[start + BLOCK + AHEAD :] = 0
    assert np.array_equal(a, block_window(pcm, start))
    assert np.array_equal(block_window(pcm, 0)[HISTORY:], pcm[: BLOCK + AHEAD])
    assert not block_window(pcm, 0)[:HISTORY].any()


def test_manifest_packing_preserves_hash_clock_and_metadata(tmp_path):
    raw = np.arange(BLOCK + 17, dtype="<i2").tobytes()
    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    row = {
        "id": "p",
        "audio": "a.wav",
        "pcm_sha256": digest,
        "speech_resumed_ms": [],
        "source_audio_end_ms": 100,
        "label": "complete",
        "speech_end_ms": 90,
    }
    manifest = tmp_path / "in.jsonl"
    manifest.write_text(json.dumps(row) + "\n")

    def encode(windows):
        assert all(len(w) == HISTORY + BLOCK + AHEAD for w in windows)
        return [[0, 1] for w in windows]

    encode.codebook_sha256 = "fixture"
    output = tmp_path / "packed" / "glm.jsonl"
    convert(manifest, output, encode, 2)
    entry = json.loads(output.read_text())
    assert entry["audio_codes"] == [[0, 1], [0, 1]]
    assert entry["available_ms"] == [len(raw) / 32] * 2
    assert (output.parent / entry["audio"]).resolve() == wav
    assert entry["source_audio_end_ms"] == 100 and entry["pcm_sha256"] == digest
    archive = tmp_path / "api-manifest.json"
    original = {
        "id": "p",
        "label": "complete",
        "stream_duration_ms": len(raw) / 32,
        "pcm_duration_ms": 100,
        "source_subgroup": "real",
    }
    archive.write_text(json.dumps({"samples": [original]}))
    legacy = {k: v for k, v in row.items() if k != "source_audio_end_ms"}
    manifest.write_text(json.dumps(legacy))
    upgraded = tmp_path / "upgraded.jsonl"
    convert(manifest, upgraded, encode, 1, archive)
    restored = json.loads(upgraded.read_text())
    assert (
        restored["source_audio_end_ms"] == 100 and restored["source_subgroup"] == "real"
    )
    with pytest.raises(FileExistsError):
        convert(manifest, upgraded, encode, 1, archive)
    archive.write_text(json.dumps({"samples": [dict(original, pcm_duration_ms=80)]}))
    manifest.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="conflicting"):
        convert(manifest, tmp_path / "bad-meta.jsonl", encode, 1, archive)
    manifest.write_text(json.dumps(dict(row, pcm_sha256="wrong")))
    with pytest.raises(ValueError, match="digest"):
        convert(manifest, tmp_path / "bad.jsonl", encode, 1)
    assert not (tmp_path / "bad.jsonl").exists()


def test_whisper_vq_blocks_guards_causal_block_size():
    from types import SimpleNamespace
    import torch
    from soulx_swift.encode_glm import WhisperVQBlocks

    class DummyEncoder(torch.nn.Module):
        def __init__(self, causal_block_size):
            super().__init__()
            self.conv1 = SimpleNamespace(stride=(1,))
            self.conv2 = SimpleNamespace(stride=(2,))
            self.config = SimpleNamespace(
                pooling_kernel_size=4, quantize_causal_block_size=causal_block_size
            )
            self.codebook = torch.nn.Embedding(8, 4)

    extractor = SimpleNamespace(hop_length=160, sampling_rate=16000)
    with pytest.raises(ValueError, match="quantize_causal_block_size"):
        WhisperVQBlocks(DummyEncoder(200), extractor, "cpu")
    with pytest.raises(ValueError, match="quantize_causal_block_size"):
        WhisperVQBlocks(DummyEncoder(None), extractor, "cpu")
    ok = WhisperVQBlocks(DummyEncoder(12), extractor, "cpu")
    assert ok.causal_block_size == 12
    override = WhisperVQBlocks(
        DummyEncoder(200), extractor, "cpu", expected_causal_block_size=200
    )
    assert override.causal_block_size == 200
    skipped = WhisperVQBlocks(
        DummyEncoder(200), extractor, "cpu", expected_causal_block_size=None
    )
    assert skipped.causal_block_size == 200
