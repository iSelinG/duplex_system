"""Single-WAV inference for a five-class state checkpoint (160 ms blocks).

The checkpoint is a ``SoulXQwen3ForStatePrediction`` bundle: Qwen3 body +
``state_head`` (5 classes) + ``config.soulx_layout``.  This entry point reuses
the repository's GLM block encoder and closed-loop decoder:

    16 kHz mono PCM16 WAV
      -> 2 GLM codes / 160 ms (encode_glm.WhisperVQBlocks)
      -> native <|audio_c|> ids -> NativeBlockDecoder (KV cache)
      -> StateStream (hold / confirm / cancel)
      -> per-block states + confirmed events

Examples:
    python -m soulx_swift.infer_wav \
        --model /path/to/checkpoint-27759 \
        --wav sample.wav --bias 1.25 --hold-ms 0

    python -m soulx_swift.infer_wav \
        --model /path/to/checkpoint-27759 \
        --wav sample.wav --bias 1.5 --hold-ms 240 \
        --minimal-fsm --output result.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import torch

from soulx_swift.data import STATES
from runtime.encode_glm import BLOCK, RATE, WhisperVQBlocks, encode_pairs
from soulx_swift.model import NativeBlockDecoder, SoulXQwen3ForStatePrediction
from runtime.turns import StateStream, allowed_state_mask

DEFAULT_GLM_TOKENIZER = Path("/data/s00930307/models/SoulX-Duplug-0.6B/glm-4-voice-tokenizer")
DEFAULT_SPEECH_TOKENIZER_ROOT = Path(
    "/data_103/s00930307/2012_model/StreamingStateModel/runtime"
)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Return (float32 mono PCM, frame count); require 16 kHz PCM16 mono."""
    with wave.open(str(path), "rb") as source:
        params = (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
        )
        if params != (1, 2, RATE):
            raise ValueError(
                f"{path}: expected 16 kHz mono PCM16 WAV, got "
                f"channels={params[0]} width={params[1] * 8}bit rate={params[2]}"
            )
        frames = source.getnframes()
        raw = source.readframes(frames)
    if not frames or len(raw) != 2 * frames:
        raise ValueError(f"{path}: empty or truncated WAV")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return pcm, frames


def load_encoder(
    glm_tokenizer: Path,
    speech_tokenizer_root: Path | None,
    device: str,
) -> tuple[WhisperVQBlocks, str]:
    """Load WhisperVQ from the original SoulX package or the local runtime copy."""
    try:
        from models.glm_4_voice.speech_tokenizer.modeling_whisper import (  # type: ignore
            WhisperVQEncoder,
        )

        source = "models.glm_4_voice"
    except ImportError:
        if speech_tokenizer_root is None or not Path(speech_tokenizer_root).is_dir():
            raise ImportError(
                "cannot import WhisperVQEncoder: put the SoulX code on PYTHONPATH "
                "or pass --speech-tokenizer-root pointing at a directory that "
                "contains speech_tokenizer/"
            ) from None
        root = str(Path(speech_tokenizer_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        from speech_tokenizer.modeling_whisper import WhisperVQEncoder  # type: ignore

        source = f"speech_tokenizer:{root}"

    from transformers import WhisperFeatureExtractor

    encoder = WhisperVQEncoder.from_pretrained(
        str(glm_tokenizer), local_files_only=True
    )
    extractor = WhisperFeatureExtractor.from_pretrained(
        str(glm_tokenizer), local_files_only=True
    )
    return WhisperVQBlocks(encoder, extractor, device), source


def _dtype(value: str):
    return None if value == "auto" else getattr(torch, value)


def run(args: argparse.Namespace) -> dict:
    if args.hold_ms < 0:
        raise ValueError("--hold-ms must be nonnegative")
    if not math.isfinite(args.bias):
        raise ValueError("--bias must be finite")
    if not 0 <= args.nonidle_min_complete_prob <= 1:
        raise ValueError("--nonidle-min-complete-prob must be in [0, 1]")
    if args.raw_complete_threshold is not None and not 0 <= args.raw_complete_threshold <= 1:
        raise ValueError("--raw-complete-threshold must be in [0, 1]")
    if args.minimal_fsm and args.fsm_table is not None:
        raise ValueError("choose either --minimal-fsm or --fsm-table")

    pcm, frames = read_wav(args.wav)
    if args.trailing_ms:
        pcm = np.concatenate(
            [pcm, np.zeros(int(round(args.trailing_ms * RATE / 1000)), dtype=np.float32)]
        )
    end_ms = len(pcm) * 1000.0 / RATE

    blocks, encoder_source = load_encoder(
        args.glm_tokenizer, args.speech_tokenizer_root, args.device
    )
    pairs = encode_pairs(pcm, blocks, args.batch_size)
    if not pairs:
        raise ValueError("no complete 160 ms block in the recording")

    model = (
        SoulXQwen3ForStatePrediction.from_pretrained(args.model, dtype=_dtype(args.dtype))
        .to(args.device)
        .eval()
    )
    layout = model.config.soulx_layout
    if tuple(layout["states"]) != STATES:
        raise ValueError(f"unexpected state order: {layout['states']}")

    fsm_table = json.loads(args.fsm_table.read_text()) if args.fsm_table else None
    allowed_next = (
        allowed_state_mask(fsm_table, args.device) if fsm_table is not None else None
    )
    decoder = NativeBlockDecoder(
        model,
        args.bias,
        nonidle_min_complete_prob=args.nonidle_min_complete_prob,
        raw_complete_threshold=args.raw_complete_threshold,
        minimal_fsm=args.minimal_fsm,
        allowed_next=allowed_next,
    )

    transitions: list[dict] = []
    stream = StateStream(
        args.hold_ms,
        decoder=decoder,
        cancel_feedback=args.cancel_feedback,
        speaking_source="segment",
        on_transition=transitions.append,
    )
    stream.start_segment(0)

    records: list[dict] = []
    audio_table = torch.tensor(layout["audio_token_ids"], device=args.device, dtype=torch.long)
    for index, pair in enumerate(pairs):
        available_ms = min((index + 1) * BLOCK * 1000.0 / RATE + 40.0, end_ms)
        # NativeBlockDecoder expects embedding ids, not raw GLM code indices.
        code_ids = torch.tensor(pair, device=args.device, dtype=torch.long)
        audio_ids = audio_table[code_ids][None]
        state, raw, reported, events = stream.push(
            audio_ids, available_ms, speaking=True
        )
        probs = raw.float().softmax(-1)[0].tolist() if raw is not None else []
        records.append(
            {
                "block": index,
                "event_ms": index * BLOCK * 1000.0 / RATE + 40.0,
                "available_ms": round(available_ms, 3),
                "state": STATES[int(state)],
                "reported": STATES[int(reported)],
                "probs": {name: round(float(p), 6) for name, p in zip(STATES, probs)},
            }
        )
        if not args.quiet:
            top = max(zip(STATES, probs), key=lambda item: item[1]) if probs else ("-", 0.0)
            print(
                f"{index:4d} {records[-1]['event_ms']:8.0f}ms  "
                f"{STATES[int(state)]:<11} reported={STATES[int(reported)]:<11} "
                f"p={top[0]}:{top[1]:.3f}"
            )

    stream.advance(end_ms)
    stream.end_segment(reason="eof")

    if not args.quiet:
        for event in transitions:
            print(
                f"EVENT {event['kind']:<9} block={event.get('block_index')} "
                f"event_ms={event.get('event_ms')} "
                f"available_ms={event.get('available_ms')} reason={event.get('reason')}"
            )

    result = {
        "model": args.model,
        "wav": str(args.wav),
        "encoder_source": encoder_source,
        "glm_tokenizer": str(args.glm_tokenizer),
        "audio_ms": round(frames * 1000.0 / RATE, 3),
        "observed_until_ms": round(end_ms, 3),
        "trailing_ms": args.trailing_ms,
        "bias": args.bias,
        "hold_ms": args.hold_ms,
        "cancel_feedback": args.cancel_feedback,
        "nonidle_min_complete_prob": args.nonidle_min_complete_prob,
        "raw_complete_threshold": args.raw_complete_threshold,
        "minimal_fsm": args.minimal_fsm,
        "fsm_table": str(args.fsm_table) if args.fsm_table else None,
        "blocks": records,
        "events": transitions,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        if not args.quiet:
            print(f"[info] wrote {args.output}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="five-class checkpoint directory")
    parser.add_argument("--wav", required=True, type=Path, help="16 kHz mono PCM16 WAV")
    parser.add_argument(
        "--glm-tokenizer",
        type=Path,
        default=DEFAULT_GLM_TOKENIZER,
        help="complete GLM-4-Voice / WhisperVQ tokenizer directory",
    )
    parser.add_argument(
        "--speech-tokenizer-root",
        type=Path,
        default=DEFAULT_SPEECH_TOKENIZER_ROOT,
        help="directory containing speech_tokenizer/ (used when the SoulX package is absent)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto"
    )
    parser.add_argument("--bias", type=float, default=0.0)
    parser.add_argument("--hold-ms", type=int, default=0)
    parser.add_argument(
        "--cancel-feedback", choices=("incomplete", "nonidle", "none"), default=None
    )
    parser.add_argument("--nonidle-min-complete-prob", type=float, default=0.0)
    parser.add_argument("--raw-complete-threshold", type=float)
    parser.add_argument("--minimal-fsm", action="store_true")
    parser.add_argument("--fsm-table", type=Path)
    parser.add_argument(
        "--trailing-ms",
        type=float,
        default=600.0,
        help="append silence before encoding (default: 600 ms)",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, help="write the per-block result JSON")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
