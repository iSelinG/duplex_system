"""Decode and resample supported PCM WAV data to the configured mono PCM stream."""

import io
import sys
import wave
from array import array
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class DecodedWav:
    """Describe source WAV metadata and the converted mono PCM16 payload."""
    pcm_s16le: bytes
    source_sample_rate: int
    source_channels: int
    source_sample_width_bits: int
    source_frames: int
    target_sample_rate: int
    target_samples: int

    @property
    def duration_ms(self) -> float:
        return self.target_samples * 1000.0 / self.target_sample_rate


def _decode_sample(raw: bytes, width: int) -> float:
    if width == 1:
        return (raw[0] - 128) / 128.0
    value = int.from_bytes(raw, byteorder="little", signed=True)
    scale = float(1 << (width * 8 - 1))
    return max(-1.0, min(1.0, value / scale))


def _mono_samples(raw: bytes, channels: int, sample_width: int) -> Tuple[float, ...]:
    frame_width = channels * sample_width
    if frame_width <= 0 or len(raw) % frame_width:
        raise ValueError("wav_frame_data_is_truncated")
    samples = []
    for frame_offset in range(0, len(raw), frame_width):
        total = 0.0
        for channel in range(channels):
            offset = frame_offset + channel * sample_width
            total += _decode_sample(raw[offset : offset + sample_width], sample_width)
        samples.append(total / channels)
    return tuple(samples)


def _resample_linear(samples: Tuple[float, ...], source_rate: int, target_rate: int) -> Tuple[float, ...]:
    if source_rate == target_rate or not samples:
        return samples
    output_count = max(1, round(len(samples) * target_rate / source_rate))
    scale = source_rate / target_rate
    output = []
    for index in range(output_count):
        position = index * scale
        left = min(int(position), len(samples) - 1)
        right = min(left + 1, len(samples) - 1)
        fraction = position - left
        output.append(samples[left] * (1.0 - fraction) + samples[right] * fraction)
    return tuple(output)


def _encode_pcm_s16le(samples: Tuple[float, ...]) -> bytes:
    values = array("h", (round(max(-1.0, min(1.0, value)) * 32767.0) for value in samples))
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def decode_pcm_wav(payload: bytes, target_sample_rate: int = 16000) -> DecodedWav:
    if not payload:
        raise ValueError("empty_wav_file")
    try:
        with wave.open(io.BytesIO(payload), "rb") as reader:
            if reader.getcomptype() != "NONE":
                raise ValueError("compressed_wav_is_not_supported")
            channels = reader.getnchannels()
            sample_rate = reader.getframerate()
            sample_width = reader.getsampwidth()
            frame_count = reader.getnframes()
            if channels < 1 or sample_rate < 1:
                raise ValueError("invalid_wav_format")
            if sample_width not in (1, 2, 3, 4):
                raise ValueError("unsupported_wav_sample_width")
            raw = reader.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid_or_unsupported_wav") from exc

    mono = _mono_samples(raw, channels, sample_width)
    normalized = _resample_linear(mono, sample_rate, target_sample_rate)
    return DecodedWav(
        pcm_s16le=_encode_pcm_s16le(normalized),
        source_sample_rate=sample_rate,
        source_channels=channels,
        source_sample_width_bits=sample_width * 8,
        source_frames=frame_count,
        target_sample_rate=target_sample_rate,
        target_samples=len(normalized),
    )
