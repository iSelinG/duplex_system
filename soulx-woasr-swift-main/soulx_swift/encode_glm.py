"""Prepare GLM code pairs from the aligned 16 kHz mono PCM16 WAV manifest."""

import argparse
import errno
import fcntl
import hashlib
import json
import os
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

from .block_clock import BLOCK_MS, LOOKAHEAD_MS, block_availability_ms
from .vad_start import round_windows

RATE, HISTORY, CODE = 16000, 15360, 1280
BLOCK = BLOCK_MS * RATE // 1000
AHEAD = LOOKAHEAD_MS * RATE // 1000
EXPECTED_CAUSAL_BLOCK_SIZE = 12


def block_window(pcm, start):
    left, right = start - HISTORY, start + BLOCK + AHEAD
    return np.pad(
        pcm[max(0, left) : min(len(pcm), right)],
        (max(0, -left), max(0, right - len(pcm))),
    )


class WhisperVQBlocks:
    def __init__(
        self,
        encoder,
        extractor,
        device,
        expected_causal_block_size=EXPECTED_CAUSAL_BLOCK_SIZE,
    ):
        self.encoder = encoder.eval().to(device)
        self.extractor = extractor
        self.device = device
        self.frames = (
            encoder.conv1.stride[0]
            * encoder.conv2.stride[0]
            * (encoder.config.pooling_kernel_size or 1)
        )
        if (
            self.frames * extractor.hop_length != CODE
            or extractor.sampling_rate != RATE
        ):
            raise ValueError("Expected an 80 ms GLM code at 16 kHz")
        causal_block_size = getattr(encoder.config, "quantize_causal_block_size", None)
        if (
            expected_causal_block_size is not None
            and causal_block_size != expected_causal_block_size
        ):
            raise ValueError(
                f"Expected GLM WhisperVQEncoder quantize_causal_block_size="
                f"{expected_causal_block_size}, got {causal_block_size!r}. "
                "Patch glm-4-voice-tokenizer/config.json (HF default 200 mismatches "
                "trained SoulX 160 ms blocks) or pass --causal-block-size explicitly."
            )
        self.causal_block_size = causal_block_size
        # Same canonical float32 digest as soulx_swift.prepare.tensor_digest.
        weights = encoder.codebook.weight.detach().float().cpu().contiguous()
        self.codebook_sha256 = hashlib.sha256(weights.numpy().tobytes()).hexdigest()

    @torch.inference_mode()
    def __call__(self, windows):
        batch = self.extractor(
            windows,
            sampling_rate=RATE,
            return_attention_mask=True,
            return_tensors="pt",
            padding="longest",
            pad_to_multiple_of=CODE,
        )
        batch = batch.to(self.device)
        batch["input_features"] = batch["input_features"].to(
            next(self.encoder.parameters()).dtype
        )
        codes = self.encoder(**batch).quantized_token_ids
        mask = batch.attention_mask[:, :: self.frames].bool()
        first = HISTORY // CODE
        if (
            codes.shape != mask.shape
            or not mask[:, first : first + 2].all()
            or codes.shape[1] < first + 2
        ):
            raise ValueError(
                "GLM encoder did not return two valid target codes per block"
            )
        return codes[:, first : first + 2].tolist()


def encode_pairs(pcm, encode_windows, batch_size):
    pairs = []
    for start in range(0, len(pcm), batch_size * BLOCK):
        windows = [
            block_window(pcm, pos)
            for pos in range(start, min(len(pcm), start + batch_size * BLOCK), BLOCK)
        ]
        batch_codes = encode_windows(windows)
        if len(batch_codes) != len(windows) or any(
            len(pair) != 2 for pair in batch_codes
        ):
            raise ValueError("expected two GLM codes per target block")
        pairs.extend(batch_codes)
    return pairs


def convert(
    manifest,
    output,
    encode_windows,
    batch_size,
    archive_manifest=None,
    vad=None,
    round_end="silero",
):
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = None
    if archive_manifest is not None:
        samples = json.loads(archive_manifest.read_text())["samples"]
        metadata = {r["id"]: r for r in samples}
        if len(metadata) != len(samples):
            raise ValueError("Duplicate recording IDs in archive manifest")
    seen = set()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "coded.jsonl"
        with manifest.open() as source, stage.open("w") as dest:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                sid = row["id"]
                if not isinstance(sid, str) or not sid or sid in seen:
                    raise ValueError(f"Invalid or duplicate recording id: {sid!r}")
                seen.add(sid)
                path = (manifest.parent / row["audio"]).resolve()
                with wave.open(str(path), "rb") as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
                        1,
                        2,
                        RATE,
                    ):
                        raise ValueError(f"{sid}: expected 16 kHz mono PCM16 WAV")
                    frames = wav.getnframes()
                    raw = wav.readframes(frames)
                if not frames or len(raw) != 2 * frames:
                    raise ValueError(f"{sid}: empty or truncated WAV")
                if (
                    "pcm_sha256" in row
                    and hashlib.sha256(raw).hexdigest() != row["pcm_sha256"]
                ):
                    raise ValueError(f"{sid}: archive PCM digest mismatch")
                end = frames / 16
                if row.get("observed_until_ms", end) != end:
                    raise ValueError(
                        f"{sid}: WAV and manifest observation windows differ"
                    )
                if metadata is not None:
                    original = metadata[sid]
                    if (
                        original["stream_duration_ms"] != end
                        or original["label"] != row["label"]
                    ):
                        raise ValueError(
                            f"{sid}: archive metadata and recording disagree"
                        )
                    source_end = original["pcm_duration_ms"]
                    if not 0 <= source_end <= end:
                        raise ValueError(f"{sid}: invalid original duration")
                    for key, value in (
                        ("source_audio_end_ms", source_end),
                        ("source_subgroup", original["source_subgroup"]),
                    ):
                        if row.get(key) is not None and row[key] != value:
                            raise ValueError(f"{sid}: conflicting archive {key}")
                        row[key] = value
                pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
                pairs = encode_pairs(pcm, encode_windows, batch_size)
                if vad is not None:
                    from .vad_start import silero_timeline

                    endpoint, marks = silero_timeline(
                        (pcm[i : i + 512] for i in range(0, frames, 512)), vad
                    )
                    for key, value in (
                        ("silero_marks", marks),
                        ("last_voiced_ms", endpoint),
                        (
                            "speech_resumed_ms",
                            [m["frame_end_ms"] for m in marks if m["voiced"]],
                        ),
                    ):
                        if key in row and row[key] != value:
                            raise ValueError(
                                f"{sid}: {key} differs from the supplied Silero checkpoint"
                            )
                        row[key] = value
                if "silero_marks" in row:
                    banks = {}
                    for start_ms, stop_ms in round_windows(
                        row["silero_marks"], end, round_end
                    ).items():
                        origin, stop = int(start_ms * 16), int(stop_ms * 16)
                        if origin == 0:
                            continue  # shares recording-local codes
                        banks[str(origin)] = encode_pairs(
                            pcm[origin:stop], encode_windows, batch_size
                        )
                    row["round_audio_codes"] = banks
                    row["round_code_end"] = round_end
                row.update(
                    audio=os.path.relpath(path, output.parent.resolve()),
                    audio_codes=pairs,
                    observed_until_ms=end,
                    available_ms=block_availability_ms(len(pairs), end),
                    glm_codebook_sha256=encode_windows.codebook_sha256,
                )
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=dest)
        if not seen:
            raise ValueError("Expected a nonempty manifest")
        try:
            os.link(stage, output)
        except OSError as exc:
            if exc.errno not in (
                errno.EPERM,
                errno.EXDEV,
                errno.EOPNOTSUPP,
                errno.ENOSYS,
                errno.EACCES,
            ):
                raise
            # Serialize the no-overwrite check on filesystems without hard links.
            directory = os.open(output.parent, os.O_RDONLY)
            try:
                fcntl.flock(directory, fcntl.LOCK_EX)
                if output.exists():
                    raise FileExistsError(output)
                os.replace(stage, output)
            finally:
                os.close(directory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--glm-tokenizer",
        required=True,
        help="Local complete WhisperVQ encoder checkpoint",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument(
        "--archive-manifest",
        type=Path,
        help="Optional original API manifest.json to recover WAV duration and source subgroup",
    )
    p.add_argument(
        "--silero-jit",
        type=Path,
        help="Generate causal speaking marks and segment-local GLM codes from WAV",
    )
    p.add_argument(
        "--round-end",
        choices=("silero", "explicit"),
        default="silero",
        help="Use explicit for round banks that can continue until EOF",
    )
    p.add_argument(
        "--causal-block-size",
        type=int,
        default=EXPECTED_CAUSAL_BLOCK_SIZE,
        help="Required WhisperVQEncoder quantize_causal_block_size (default: 12; pass 0 to skip check)",
    )
    args = p.parse_args()
    from models.glm_4_voice.speech_tokenizer.modeling_whisper import WhisperVQEncoder
    from transformers import WhisperFeatureExtractor

    encoder = WhisperVQEncoder.from_pretrained(
        args.glm_tokenizer, local_files_only=True
    )
    extractor = WhisperFeatureExtractor.from_pretrained(
        args.glm_tokenizer, local_files_only=True
    )
    convert(
        args.data,
        args.output,
        WhisperVQBlocks(
            encoder,
            extractor,
            args.device,
            expected_causal_block_size=args.causal_block_size or None,
        ),
        args.batch_size,
        args.archive_manifest,
        torch.jit.load(str(args.silero_jit), map_location="cpu").eval()
        if args.silero_jit
        else None,
        round_end=args.round_end,
    )


if __name__ == "__main__":
    main()
