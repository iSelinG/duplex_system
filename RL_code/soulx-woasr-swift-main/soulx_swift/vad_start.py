"""External start gate for 16 kHz mono Silero frames. The decoder receives PCM only."""

from collections import deque

import numpy as np
import torch


class SileroStartGate:
    def __init__(self, threshold=0.5, min_silence_ms=500, pre_roll_ms=500):
        if not 0 <= threshold <= 1 or min_silence_ms <= 0 or pre_roll_ms < 0:
            raise ValueError("Invalid start gate parameters")
        self.threshold = threshold
        self.min_silence_samples = int(min_silence_ms * 16)
        self.pre_roll_samples = int(pre_roll_ms * 16)
        self.history = deque(maxlen=(self.pre_roll_samples + 511) // 512)
        self.samples = 0
        self.last_speech_end = None
        self.was_voiced = False
        self.in_round = False

    def push(self, pcm, probability):
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.shape != (512,) or not 0 <= probability <= 1:
            raise ValueError("Expected one 512-sample Silero frame and its probability")
        voiced = probability >= self.threshold
        resumed = voiced and not self.was_voiced
        start = voiced and (
            self.last_speech_end is None
            or self.samples - self.last_speech_end >= self.min_silence_samples
        )
        self.samples += len(pcm)
        if voiced:
            self.last_speech_end = self.samples
        changed = self.was_voiced != voiced
        self.was_voiced = voiced
        if start:
            self.in_round = True
        ended = (
            self.in_round
            and not voiced
            and self.samples - self.last_speech_end >= self.min_silence_samples
        )
        if ended:
            self.in_round = False
        if start and self.history:
            history = np.concatenate(list(self.history))[-self.pre_roll_samples :]
            data = np.concatenate((history, pcm))
        else:
            data = pcm
        self.history.append(pcm.copy())
        return {
            "start_ms": (self.samples - len(data)) / 16 if start else None,
            "frame_end_ms": self.samples / 16,
            "speech_resumed": resumed,
            "voiced": voiced,
            "changed": changed,
            "end": ended,
            "pcm": data,
        }


@torch.inference_mode()
def silero_timeline(frames, vad):
    """Strict archive endpoint and causal speech-onset timestamps for one recording."""
    vad.reset_states()
    gate = SileroStartGate()
    endpoint = None
    marks = []
    for i, frame in enumerate(frames):
        full = len(frame) == 512
        padded = frame if full else np.pad(frame, (0, 512 - len(frame)))
        probability = float(vad(torch.from_numpy(padded), 16000))
        at_ms = (i + 1) * 32
        if probability > 0.5:
            endpoint = at_ms
        if full:
            observation = gate.push(frame, probability)
            if observation["changed"] or observation["end"]:
                marks.append(
                    {
                        k: observation[k]
                        for k in ("frame_end_ms", "voiced", "start_ms", "end")
                    }
                )
    return endpoint, marks


def silero_marks(frames, vad):
    endpoint, marks = silero_timeline(frames, vad)
    return endpoint, [m["frame_end_ms"] for m in marks if m["voiced"]]


def round_windows(marks, end, round_end="silero"):
    """Absolute bounds for preparing codes. The first start can run continuously to EOF."""
    windows = {}
    active = None
    for mark in marks:
        origin = mark["start_ms"]
        if origin is not None:
            active = origin
            windows[origin] = end
        if mark["end"] and active is not None:
            if len(windows) > 1 and round_end == "silero":
                windows[active] = mark["frame_end_ms"]
            active = None
    return windows
