"""Run closed-loop bias/hold configurations and score paired clips on the confirmation clock."""

import argparse
import json
import math
import tempfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field, fields, replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from .block_clock import BLOCK_MS, block_availability_ms, block_event_ms
from .data import (
    BACKCHANNEL_CLASS,
    NONIDLE_CLASS,
    STATES,
    encode_sequence,
    row_sequence,
)
from .rounds import decode_rounds
from .turn_diagnostics import (
    annotate_transitions,
    block_decisions,
    candidate_decisions,
    neg_changes,
    source_boundary,
    summarize_recordings,
)
from .turns import (
    COMPLETE,
    DEFAULT_IDLE_THRESHOLD,
    allowed_state_mask,
    check_argmax_options,
    effective_complete_threshold,
    intent_thresholds,
    next_states,
    replay,
    resolve_hold_scope,
    transition_logits,
    validate_intent_threshold,
)
from .vad_start import round_windows

POS = ("on_time", "early", "miss")
NEG = ("false_interrupt", "correct_hold")
METRICS = ("on_time", "early", "miss", "false_interrupt")


def effective_round_end(row, override):
    prepared = row.get("round_code_end", "silero")
    if prepared not in ("explicit", "silero"):
        raise ValueError(f"{row['id']}: unknown round_code_end {prepared!r}")
    return override or prepared


@dataclass(frozen=True)
class TurnOptions:
    segment_mode: str = "continuous"
    round_end: str | None = None
    hold_scope: str = "round"
    speaking_source: str = "vad"
    finalize_mode: str = "raw"
    raw_complete_threshold: float | None = None
    idle_threshold: float = DEFAULT_IDLE_THRESHOLD
    nonidle_min_complete_prob: float = 0.0
    minimal_fsm: bool = False
    fsm_table: Path | None = None
    reset_on_candidate: bool = False
    trace_blocks: bool = False
    force_first_nonidle: bool = False
    cancel_while_voiced: bool = False
    accept_intent_threshold: float | None = None
    barge_in_threshold: float | None = None
    confirmation_mode: str = "1"

    @classmethod
    def from_args(cls, args):
        values = {f.name: getattr(args, f.name, f.default) for f in fields(cls)}
        for key in ("accept_intent_threshold", "barge_in_threshold"):
            values[key] = validate_intent_threshold(values[key])
        values["hold_scope"] = resolve_hold_scope(
            values["finalize_mode"],
            getattr(args, "hold_scope", None),
            getattr(args, "cancel_feedback", None),
            values["reset_on_candidate"],
        )
        if values["finalize_mode"] == "argmax":
            for bias in getattr(args, "bias", [0]):
                check_argmax_options(
                    bias,
                    values["nonidle_min_complete_prob"],
                    values["raw_complete_threshold"],
                    values["idle_threshold"],
                    values["minimal_fsm"],
                    values["fsm_table"],
                    values["force_first_nonidle"],
                )
        values["raw_complete_threshold"] = effective_complete_threshold(
            values["finalize_mode"], values["raw_complete_threshold"]
        )
        return cls(**values)

    @property
    def needs_marks(self):
        return (
            self.segment_mode != "continuous"
            or self.cancel_while_voiced
            or (
                self.raw_complete_threshold is not None
                and self.speaking_source == "vad"
            )
        )

    @property
    def needs_native_trajectory(self):
        return (
            self.segment_mode != "continuous"
            or self.trace_blocks
            or self.reset_on_candidate
            or self.hold_scope == "posthoc"
            or self.raw_complete_threshold is not None
            or self.minimal_fsm
            or self.force_first_nonidle
            or self.cancel_while_voiced
            or self.fsm_table is not None
            or self.accept_intent_threshold is not None
            or self.barge_in_threshold is not None
        )


@dataclass
class DecodedClip:
    states: list
    availability_ms: list
    observed_until_ms: float
    decisions: dict
    blocked_nonidle_promotions: list = field(default_factory=list)

    rounds: list = field(default_factory=list)
    suppressed_raw_complete: list = field(default_factory=list)
    finalize_overrides: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    intent_prob: list = field(default_factory=list)
    intent_suppressed: list = field(default_factory=list)
    barge_in_triggered: list = field(default_factory=list)
    barge_in_active: list = field(default_factory=list)

    def __iter__(self):
        # Preserve the three-value decoder factory interface.
        return iter((self.states, self.availability_ms, self.observed_until_ms))


class NativeDecoder:
    def __init__(self, args):
        from .model import SoulXQwen3ForStatePrediction

        self.model = (
            SoulXQwen3ForStatePrediction.from_pretrained(args.model, dtype=args.dtype)
            .to(args.device)
            .eval()
        )
        self.options = TurnOptions.from_args(args)
        self.intent = getattr(self.model.config, "soulx_intent", None)
        if self.intent is None and self.options.accept_intent_threshold is not None:
            raise ValueError("--accept-intent-threshold requires a turn intent head")
        if self.options.barge_in_threshold is not None and (
            self.intent is None or self.intent["version"] != 2
        ):
            raise ValueError("--barge-in-threshold requires a v2 turn intent head")
        accept, barge = intent_thresholds(
            self.intent,
            self.options.accept_intent_threshold,
            self.options.barge_in_threshold,
        )
        self.options = replace(
            self.options, accept_intent_threshold=accept, barge_in_threshold=barge
        )
        path = self.options.fsm_table
        self.fsm_table = json.loads(Path(path).read_text()) if path else None
        self.allowed_next = (
            allowed_state_mask(self.fsm_table, args.device) if path else None
        )
        self.layout = self.model.config.soulx_layout
        if tuple(self.layout["states"]) != STATES:
            raise ValueError("Unexpected state head ordering")
        self.table = torch.tensor(self.layout["audio_token_ids"], device=args.device)
        self.codebook_hash = getattr(self.model.config, "soulx_export", {}).get(
            "codebook_sha256"
        )

    def map_codes(self, codes):
        pairs = torch.as_tensor(codes)
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or pairs.dtype != torch.int64
            or not len(pairs)
        ):
            raise ValueError("Expected nonempty pairs of integer GLM code indices")
        if pairs.min() < 0 or pairs.max() >= len(self.table):
            raise ValueError("GLM code outside the prepared codebook")
        return self.table[pairs.to(self.table.device)]

    def inputs(self, row):
        layout, table, codebook_hash = self.layout, self.table, self.codebook_hash
        if (
            codebook_hash
            and "glm_codebook_sha256" in row
            and row["glm_codebook_sha256"] != codebook_hash
        ):
            raise ValueError(
                f"{row['id']}: GLM codebook differs from the prepared state model"
            )
        if "audio_codes" in row:
            audio = self.map_codes(row["audio_codes"])
        else:
            encoded = encode_sequence(
                row_sequence(row), layout, block_loss_mask=row.get("block_loss_mask")
            )
            ids = torch.tensor(encoded["input_ids"], device=table.device)
            audio = ids[2:].reshape(-1, 3)[:, :2]
        if (
            self.options.segment_mode == "continuous"
            and 3 * len(audio) + 1 > self.model.config.max_position_embeddings
        ):
            raise ValueError(f"{row['id']}: exceeds decoder capacity")
        end = row["observed_until_ms"]
        if not (len(audio) - 1) * BLOCK_MS < end <= block_event_ms(len(audio)):
            raise ValueError(
                f"{row['id']}: observed audio duration and GLM block count disagree"
            )
        times = row.get("available_ms")
        if times is None:
            times = block_availability_ms(len(audio), end)
        return audio, times, end

    def trajectories(self, row, bias, holds, feedback):
        audio, times, end = self.inputs(row)
        round_end = effective_round_end(row, self.options.round_end)
        marks = row.get("silero_marks")
        if marks is None:
            if self.options.needs_marks:
                raise ValueError(
                    f"{row['id']}: causal Silero marks required; prepare WAV with encode_glm --silero-jit"
                )
            marks = [
                {"frame_end_ms": t, "voiced": True, "end": False, "start_ms": None}
                for t in row.get("speech_resumed_ms", [])
            ]

        windows = round_windows(marks, end, row.get("round_code_end", "silero"))

        def load_blocks(origin):
            if origin == 0:
                return audio, times
            key = str(int(origin * 16))
            banks = row.get("round_audio_codes", {})
            if key not in banks:
                raise ValueError(
                    f"{row['id']}: missing round-local GLM codes at {origin} ms; run encode_glm --silero-jit"
                )
            pairs = self.map_codes(banks[key])
            stop = windows[origin]
            if round_end == "explicit" and stop < end:
                raise ValueError(
                    "Explicit round end requires full segment codes: run encode_glm --round-end explicit"
                )
            if len(pairs) != math.ceil((stop - origin) / BLOCK_MS):
                raise ValueError(
                    f"{row['id']}: truncated/mismatched GLM round at {origin} ms"
                )
            return pairs, block_availability_ms(len(pairs), end, origin)

        for hold in holds:
            yield (
                hold,
                *self.decode_hold(
                    load_blocks, marks, end, bias, hold, feedback, round_end
                ),
            )

    def decode_hold(self, load_blocks, marks, end, bias, hold, feedback, round_end):
        from .model import NativeBlockDecoder

        policy = self.options
        options = {
            "raw_complete_threshold": policy.raw_complete_threshold,
            "finalize_mode": policy.finalize_mode,
            "idle_threshold": policy.idle_threshold,
            "minimal_fsm": policy.minimal_fsm,
            "allowed_next": self.allowed_next,
            "force_first_nonidle": policy.force_first_nonidle,
        }
        decoder = NativeBlockDecoder(
            self.model,
            bias,
            nonidle_min_complete_prob=policy.nonidle_min_complete_prob,
            accept_intent_threshold=policy.accept_intent_threshold,
            **options,
        )
        intent_trace = [] if self.intent is not None else None
        barge_in_trace = [] if policy.barge_in_threshold is not None else None
        steps, events, transitions, rounds = decode_rounds(
            decoder,
            policy.segment_mode,
            hold,
            feedback,
            policy.speaking_source,
            marks,
            end,
            load_blocks,
            round_end=round_end,
            hold_scope=policy.hold_scope,
            reset_on_candidate=policy.reset_on_candidate,
            cancel_while_voiced=policy.cancel_while_voiced,
            intent_trace=intent_trace,
            barge_in_threshold=policy.barge_in_threshold,
            confirmation_mode=policy.confirmation_mode,
            barge_in_trace=barge_in_trace,
        )
        if not steps:
            return DecodedClip([], [], end, {}, rounds=rounds), events, transitions
        prev_column, state_column, raw_column, voice_column, times, audio_pairs = zip(
            *steps, strict=True
        )
        previous, states, raw = map(torch.cat, (prev_column, state_column, raw_column))
        speaking = torch.tensor(voice_column, device=states.device)
        options["speaking"] = speaking
        indices = [
            t["trajectory_index"] for t in transitions if t["kind"] == "candidate"
        ]
        decisions = candidate_decisions(
            states,
            raw,
            bias,
            previous=previous,
            indices=indices,
            nonidle_min_complete_prob=policy.nonidle_min_complete_prob,
            **options,
        )
        blocked = []
        if policy.nonidle_min_complete_prob and bias > 0:
            uniform = next_states(raw, previous, bias, **options)
            blocked = torch.where((uniform == COMPLETE) & (states != COMPLETE))[
                0
            ].tolist()
        suppressed = []
        overrides = []
        blocks = []
        if policy.finalize_mode == "allowed" or policy.trace_blocks:
            scores = transition_logits(
                raw,
                previous,
                bias,
                policy.nonidle_min_complete_prob,
                policy.minimal_fsm,
                self.allowed_next,
            )
            if policy.trace_blocks:
                blocks = block_decisions(
                    rounds, times, audio_pairs, speaking, previous, raw, scores, states
                )
        if policy.finalize_mode == "allowed":
            candidates = scores.argmax(-1)
            idx = torch.where(candidates != states)[0]
            allowed_p = (
                scores[idx]
                .float()
                .softmax(-1)
                .gather(-1, candidates[idx, None])
                .flatten()
            )
            for i, candidate, p, voice in zip(
                idx.tolist(),
                candidates[idx].tolist(),
                allowed_p.tolist(),
                speaking[idx].tolist(),
                strict=True,
            ):
                overrides.append(
                    {
                        "trajectory_index": i,
                        "candidate": STATES[candidate],
                        "allowed_probability": p,
                        "speaking": voice,
                        "final": "nonidle",
                    }
                )
        elif policy.raw_complete_threshold is not None:
            ungated = next_states(
                raw,
                previous,
                bias,
                policy.nonidle_min_complete_prob,
                minimal_fsm=policy.minimal_fsm,
                allowed_next=self.allowed_next,
                force_first_nonidle=policy.force_first_nonidle,
            )
            suppressed = torch.where((ungated == COMPLETE) & (states != COMPLETE))[
                0
            ].tolist()
        intent_prob, intent_suppressed = [], []
        if intent_trace is not None:
            probabilities, rejections = zip(*intent_trace, strict=True)
            intent_prob = torch.cat(probabilities).tolist()
            intent_suppressed = torch.cat(rejections).tolist()
            for i, decision in decisions.items():
                decision["intent_prob"] = intent_prob[i]
            for i, block in enumerate(blocks):
                block["intent_prob"] = intent_prob[i]
                block["intent_suppressed"] = intent_suppressed[i]
        triggered, active = [], []
        if barge_in_trace is not None:
            for i, (edge, held) in enumerate(barge_in_trace):
                triggered.append(edge)
                active.append(held)
                if i in decisions:
                    decisions[i]["barge_in_triggered"] = edge
                    decisions[i]["barge_in_active"] = held
                if blocks:
                    blocks[i]["barge_in_triggered"] = edge
                    blocks[i]["barge_in_active"] = held
        return (
            DecodedClip(
                states.tolist(),
                list(times),
                end,
                decisions,
                blocked,
                rounds,
                suppressed,
                overrides,
                blocks,
                intent_prob,
                intent_suppressed,
                triggered,
                active,
            ),
            events,
            transitions,
        )

    def __call__(self, row, bias):
        # Keep the plain model-only decoder factory API for external callers.
        _, clip, _, _ = next(self.trajectories(row, bias, [0], "none"))
        return clip


def native_decoder(args):
    return NativeDecoder(args)


def fixed_trajectories(decode, row, bias, holds):
    clip = decode(row, bias)
    states, times, end = clip
    for hold in holds:
        transitions = []
        events = replay(
            states,
            times,
            row.get("speech_resumed_ms", []),
            end,
            hold,
            on_transition=transitions.append,
        )
        yield (
            hold,
            DecodedClip(
                states,
                times,
                end,
                getattr(clip, "decisions", {}),
                getattr(clip, "blocked_nonidle_promotions", []),
            ),
            events,
            transitions,
        )


ARCHIVE_WINDOW_MS = (-150, 600)


def first_event(row, events, bounds, *, offset_ms=0):
    """Archive API compatibility: score the annotated block position."""
    return first_event_detail(row, events, bounds, offset_ms=offset_ms, clock="event")[
        "outcome"
    ]


def first_event_detail(row, events, bounds, *, offset_ms=0, clock="confirmed"):
    label = row["label"]
    first = events[0][f"{clock}_ms"] + offset_ms if events else None
    if first is not None and (not math.isfinite(first) or first < 0):
        raise ValueError("Invalid first event time")
    delta = reason = None
    if label in ("backchannel", "incomplete"):
        outcome = "false_interrupt" if events else "correct_hold"
    elif label in ("complete", "wait"):
        end = row["speech_end_ms"]
        if not math.isfinite(end) or end < 0:
            raise ValueError("Invalid positive speech endpoint")
        if first is None:
            outcome, reason = "miss", "no_event"
        else:
            delta = first - end
            if delta < bounds[0]:
                outcome = "early"
            elif delta <= bounds[1]:
                outcome = "on_time"
            else:
                outcome, reason = "miss", "late"
    else:
        raise ValueError(f"Unknown EasyTurn label: {label}")
    return {
        "first_complete_ms": first,
        "delta_ms": delta,
        "outcome": outcome,
        "miss_reason": reason,
    }


def check_outcome(row, outcome):
    if row["label"] in ("complete", "wait") and outcome in POS:
        return
    if row["label"] in ("incomplete", "backchannel") and outcome in NEG:
        return
    raise ValueError(
        f"{row['id']}: outcome {outcome!r} incompatible with label {row['label']!r}"
    )


def load_scorer(path):
    spec = spec_from_file_location("easyturn_v4_adapter", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score


def paired_summary(outcomes, baseline, draws, seed):
    """Stratified paired utterance bootstrap, equal weight per recording."""
    if draws < 1 or not baseline or not outcomes:
        raise ValueError("Expected outcomes and a positive bootstrap draw count")
    ids = sorted(baseline)
    if any(group.keys() != baseline.keys() for group in outcomes.values()):
        raise ValueError("All configurations and the baseline must cover identical IDs")
    names = list(outcomes)
    result = {name: {} for name in names}
    rng = np.random.default_rng(seed)
    for categories in (POS, NEG):
        group = [i for i in ids if baseline[i] in categories]
        if not group:
            raise ValueError("Need both positive and negative samples")
        values = np.array(
            [[baseline[i] for i in group]]
            + [[outcomes[name][i] for i in group] for name in names]
        )
        if not np.isin(values, categories).all():
            raise ValueError("Paired recordings changed POS/NEG stratum")
        codes = np.array([[categories.index(v) for v in row] for row in values])
        counts = np.stack(
            [
                (codes == categories.index(m)).astype(float)
                for m in categories
                if m in METRICS
            ]
        )
        # Share every draw across metrics and configurations. Each sampled ID carries
        # both its candidate outcome and its baseline outcome.
        diff = counts[:, 1:] - counts[:, :1]
        samples = []
        for start in range(0, draws, 128):
            weights = rng.multinomial(
                len(group),
                np.full(len(group), 1 / len(group)),
                size=min(128, draws - start),
            )
            samples.append(diff @ weights.T * (100 / len(group)))
        lo, hi = np.percentile(np.concatenate(samples, axis=-1), (2.5, 97.5), axis=-1)
        for mi, metric in enumerate(m for m in categories if m in METRICS):
            for ci, name in enumerate(names):
                result[name][metric] = {
                    "n": len(group),
                    "count": int(counts[mi, ci + 1].sum()),
                    "rate_percent": 100 * counts[mi, ci + 1].mean(),
                    "delta_pp": 100 * diff[mi, ci].mean(),
                    "paired_ci95_pp": [float(lo[mi, ci]), float(hi[mi, ci])],
                }
    if any(v not in POS + NEG for v in baseline.values()):
        raise ValueError("Unknown baseline outcome")
    return result


def update_confusion(confusion, row, states):
    if "state_label_ids" not in row:
        return
    ref = np.asarray(row["state_label_ids"])
    if (
        ref.shape != (len(states),)
        or not np.issubdtype(ref.dtype, np.integer)
        or not np.isin(ref, [-100, *range(5)]).all()
    ):
        raise ValueError("Expected one valid state label per block")
    keep = ref != -100
    if "block_loss_mask" in row:
        mask = np.asarray(row["block_loss_mask"])
        if mask.shape != ref.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("Invalid block loss mask")
        keep &= mask.astype(bool)
    if len(confusion) == 4:
        ref = np.where(ref == BACKCHANNEL_CLASS, NONIDLE_CLASS, ref)
    np.add.at(confusion, (ref[keep], np.asarray(states)[keep]), 1)


def state_report(confusion):
    order = STATES[: len(confusion)]
    return {
        "order": order,
        "confusion_true_by_predicted": confusion.tolist(),
        "recall": {
            s: (
                float(confusion[i, i] / confusion[i].sum())
                if confusion[i].sum()
                else None
            )
            for i, s in enumerate(order)
        },
        "complete_as_incomplete": int(confusion[2, 3]),
        "incomplete_as_complete": int(confusion[3, 2]),
    }


def read_rows(path):
    with open(path) as f:
        return [json.loads(s) for s in f if s.strip()]


def keyed_outcomes(path, clock="event", bounds=None):
    rows = read_rows(path)
    out = {}
    for row in rows:
        saved = row.get("clock_outcomes", {})
        if (
            bounds is not None
            and row.get("window_ms") is not None
            and tuple(row["window_ms"]) != tuple(bounds)
        ):
            raise ValueError(f"{row['id']}: baseline scoring window differs")
        if clock in saved:
            outcome = saved[clock]
        elif row.get("event_time") == clock or (
            "event_time" not in row and clock in ("event", "custom")
        ):
            outcome = row["outcome"]
        else:
            raise ValueError(
                f"{row['id']}: baseline has no outcomes for the {clock} clock"
            )
        if (
            bounds is not None
            and row.get("window_ms") is None
            and tuple(bounds) != ARCHIVE_WINDOW_MS
        ):
            raise ValueError(
                f"{row['id']}: baseline needs an explicit window_ms for this scoring window"
            )
        out[row["id"]] = outcome
    if len(out) != len(rows):
        raise ValueError("Duplicate baseline IDs")
    return out


def run(args, decode):
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "results"
        staged.mkdir()
        write_sweep(args, decode, staged)
        staged.rename(output)


def write_sweep(args, decode, outdir):
    rows = read_rows(args.data)
    ids = [r["id"] for r in rows]
    if (
        not rows
        or not all(isinstance(i, str) and i for i in ids)
        or len(set(ids)) != len(rows)
    ):
        raise ValueError("Expected nonempty data with unique recording IDs")
    if not all(math.isfinite(b) for b in args.bias) or any(h < 0 for h in args.hold_ms):
        raise ValueError("Invalid bias or hold")
    native = isinstance(decode, NativeDecoder)
    policy = decode.options if native else TurnOptions.from_args(args)
    has_intent = native and decode.intent is not None
    num_states = 4 if has_intent else 5
    mode = policy.segment_mode
    if policy.needs_native_trajectory and not native:
        raise ValueError("Runtime alignment requires native GLM decoder")
    if args.silero_jit:
        import soundfile as sf

        from .vad_start import silero_timeline

        vad = torch.jit.load(str(args.silero_jit), map_location="cpu").eval()
        for row in rows:
            if (
                "speech_resumed_ms" in row
                and "last_voiced_ms" in row
                and (not policy.needs_marks or "silero_marks" in row)
            ):
                continue
            with (
                sf.SoundFile(args.data.parent / row["audio"]) as audio,
                torch.inference_mode(),
            ):
                if audio.samplerate != 16000 or audio.channels != 1:
                    raise ValueError(
                        "Silero needs the same mono 16 kHz observation as the decoder"
                    )
                if (
                    "observed_until_ms" in row
                    and abs(len(audio) / 16 - row["observed_until_ms"]) > 1 / 16
                ):
                    raise ValueError("Silero and decoder observation windows differ")
                last_voiced, marks = silero_timeline(
                    audio.blocks(blocksize=512, dtype="float32"), vad
                )
            onsets = [m["frame_end_ms"] for m in marks if m["voiced"]]
            if policy.needs_marks and row.get("speech_resumed_ms", onsets) != onsets:
                raise ValueError("Silero onsets differ from manifest")
            row.setdefault("silero_marks", marks)
            row.setdefault("speech_resumed_ms", onsets)
            row.setdefault("last_voiced_ms", last_voiced)
    for row in rows:
        if "silero_marks" in row:
            onsets = [m["frame_end_ms"] for m in row["silero_marks"] if m["voiced"]]
            if row.setdefault("speech_resumed_ms", onsets) != onsets:
                raise ValueError(
                    f"{row['id']}: inconsistent Silero edges and speech onsets"
                )
    if max(args.hold_ms) and any(
        "speech_resumed_ms" not in r and "silero_marks" not in r for r in rows
    ):
        raise ValueError(
            "hold requires causal speech_resumed_ms for each recording (empty list for no onset)"
        )
    offset = getattr(args, "event_offset_ms", 0.0)
    if not math.isfinite(offset) or (args.scorer and offset):
        raise ValueError(
            "Event clock calibration requires a finite offset and the built-in scorer"
        )
    score = load_scorer(args.scorer) if args.scorer else None
    requested_clock = getattr(args, "event_time", None)
    primary = requested_clock or "confirmed"
    if score and requested_clock not in (None, "event"):
        raise ValueError(
            "--event-time applies to the built-in scorer; the custom scorer owns its clock"
        )
    bounds = args.window_ms if args.window_ms is not None else ARCHIVE_WINDOW_MS
    baseline = (
        keyed_outcomes(
            args.baseline_outcomes,
            "custom" if score else primary,
            None if score else bounds,
        )
        if args.baseline_outcomes
        else None
    )
    if baseline is not None and set(baseline) != set(ids):
        raise ValueError("Baseline and input ID sets differ")
    if baseline is not None:
        for row in rows:
            check_outcome(row, baseline[row["id"]])
    gate = policy.nonidle_min_complete_prob
    if not 0 <= gate <= 1 or (gate and not native):
        raise ValueError(
            "nonidle_min_complete_prob requires a value in [0, 1] and a native decoder when enabled"
        )
    feedback = getattr(args, "cancel_feedback", None) or (
        "incomplete" if native and policy.hold_scope == "round" else "none"
    )
    if policy.hold_scope == "posthoc" and feedback != "none":
        raise ValueError("Post-hoc hold requires --cancel-feedback none")
    if not native and feedback != "none":
        raise ValueError("Cancel feedback requires a decoder with KV rollback support")
    clock_changes = {}
    diagnostics = {}
    results = {}
    buckets = {}
    config_buckets = {}
    for bias in dict.fromkeys(args.bias):
        confusion = {
            hold: np.zeros((num_states, num_states), dtype=np.int64)
            for hold in args.hold_ms
        }
        paths = {}
        recording_stats = {}
        for hold in dict.fromkeys(args.hold_ms):
            name = f"b{bias:g}_h{hold}"
            path = outdir / f"pred_{name}"
            path.mkdir()
            paths[hold] = path
            results[name] = {}
            if not score:
                recording_stats[hold] = []
                clock_changes[name] = Counter()
        with ExitStack() as stack:
            logs = {
                h: stack.enter_context((p / "outcomes.jsonl").open("w"))
                for h, p in paths.items()
            }
            predictions = {
                h: stack.enter_context((p / "zh.jsonl").open("w"))
                for h, p in paths.items()
            }
            traces = {
                h: stack.enter_context((p / "turn_trace.jsonl").open("w"))
                for h, p in paths.items()
            }
            for row in rows:
                trajectories = (
                    decode.trajectories(row, bias, paths, feedback)
                    if native
                    and (
                        has_intent
                        or feedback != "none"
                        or policy.needs_native_trajectory
                    )
                    else fixed_trajectories(decode, row, bias, paths)
                )
                for hold, clip, events, transitions in trajectories:
                    end = clip.observed_until_ms
                    source_end = source_boundary(row, end)
                    if mode == "continuous":
                        update_confusion(confusion[hold], row, clip.states)
                    annotate_transitions(
                        transitions,
                        clip.decisions,
                        source_end,
                        row.get("last_voiced_ms"),
                    )
                    trace = {
                        "id": row["id"],
                        "label": row["label"],
                        "source_audio_end_ms": source_end,
                        "observed_until_ms": end,
                        "last_voiced_ms": row.get("last_voiced_ms"),
                        "source_subgroup": row.get("source_subgroup"),
                        "cancel_feedback": feedback,
                        "hold_scope": policy.hold_scope,
                        "finalize_mode": policy.finalize_mode,
                        "reset_on_candidate": policy.reset_on_candidate,
                        "round_end": effective_round_end(row, policy.round_end)
                        if mode == "silero-rounds"
                        else None,
                        "nonidle_min_complete_prob": gate,
                        "blocked_nonidle_promotions": clip.blocked_nonidle_promotions,
                        "rounds": clip.rounds,
                        "suppressed_raw_complete": clip.suppressed_raw_complete,
                        "finalize_overrides": clip.finalize_overrides,
                        "transitions": transitions,
                    }
                    if policy.trace_blocks:
                        trace["blocks"] = clip.blocks
                    if has_intent:
                        trace["accept_intent_threshold"] = (
                            policy.accept_intent_threshold
                        )
                        if not policy.trace_blocks:
                            # Compact arrays are indexed by trajectory_index.
                            trace["intent_prob"] = clip.intent_prob
                            trace["intent_suppressed"] = clip.intent_suppressed
                    if policy.barge_in_threshold is not None:
                        trace["barge_in_threshold"] = policy.barge_in_threshold
                        # Observed audio time, not the nominal start of the block
                        # or the later confirmation time of a completion candidate.
                        hit = next(
                            (
                                i
                                for i, fired in enumerate(clip.barge_in_triggered)
                                if fired
                            ),
                            None,
                        )
                        trace["first_barge_in_ms"] = (
                            clip.availability_ms[hit] if hit is not None else None
                        )
                        trace["first_barge_in_state"] = (
                            STATES[clip.states[hit]] if hit is not None else None
                        )
                        if not policy.trace_blocks:
                            trace["barge_in_triggered"] = clip.barge_in_triggered
                            trace["barge_in_active"] = clip.barge_in_active
                    print(
                        json.dumps(trace, ensure_ascii=False, allow_nan=False),
                        file=traces[hold],
                    )
                    name = f"b{bias:g}_h{hold}"
                    log = {"id": row["id"], "events": events}
                    if score:
                        prediction, outcome = score(row, events)
                        log["event_time"] = "custom"
                    else:
                        scores = {
                            clock: first_event_detail(
                                row,
                                events,
                                bounds,
                                clock=clock,
                                offset_ms=offset if clock == "event" else 0,
                            )
                            for clock in ("event", "deadline", "confirmed")
                        }
                        detail = scores[primary]
                        outcome = detail["outcome"]
                        shifted = first_event(
                            row, events, bounds, offset_ms=offset + BLOCK_MS
                        )
                        original = scores["event"]["outcome"]
                        if original != shifted:
                            clock_changes[name][f"{original}_to_{shifted}"] += 1
                        first_confirm = next(
                            (t for t in transitions if t["kind"] == "confirm"), None
                        )
                        recording_stats[hold].append(
                            {
                                "label": row["label"],
                                "source_subgroup": row.get("source_subgroup")
                                or "unknown",
                                "scores": scores,
                                "first_barge_in_state": trace.get(
                                    "first_barge_in_state"
                                ),
                                "first_confirm": first_confirm,
                                "first_decision": clip.decisions.get(
                                    first_confirm.get(
                                        "trajectory_index", first_confirm["block_index"]
                                    )
                                )
                                if first_confirm
                                else None,
                                "eof_drop": any(
                                    t["reason"] == "eof" for t in transitions
                                ),
                            }
                        )
                        prediction = {
                            "schema": "easyturn_first_event_v1",
                            "id": row["id"],
                            "label": row["label"],
                            "speech_end_ms": row.get("speech_end_ms"),
                            "complete_events": events,
                            **detail,
                            "outcome_plus_160ms": shifted,
                            "event_time": primary,
                            "event_offset_ms": offset,
                            "clock_scores": scores,
                        }
                        log.update(
                            event_time=primary,
                            event_offset_ms=offset,
                            window_ms=bounds,
                            clock_outcomes={
                                clock: s["outcome"] for clock, s in scores.items()
                            },
                        )
                    check_outcome(row, outcome)
                    print(
                        json.dumps(prediction, ensure_ascii=False, allow_nan=False),
                        file=predictions[hold],
                    )
                    results[name][row["id"]] = outcome
                    log["outcome"] = outcome
                    print(
                        json.dumps(log, ensure_ascii=False, allow_nan=False),
                        file=logs[hold],
                    )
        for hold, records in recording_stats.items():
            name = f"b{bias:g}_h{hold}"
            diagnostics[name] = summarize_recordings(records, primary)
            if policy.barge_in_threshold is not None:
                # One count per recording, even if its hold was cancelled.
                by_label = {}
                for record in records:
                    counts = by_label.setdefault(record["label"], Counter())
                    counts[record["first_barge_in_state"] or "none"] += 1
                diagnostics[name]["first_barge_in_by_label"] = by_label
            if 0 in paths:
                diagnostics[name]["neg_vs_same_bias_h0"] = neg_changes(
                    rows, results[f"b{bias:g}_h0"], results[name]
                )
        for hold, matrix in confusion.items():
            if matrix.sum():
                config_buckets[f"b{bias:g}_h{hold}"] = state_report(matrix)
                # Restoring ownership on cancel can change later states even
                # with post-hoc hold and no KV rollback.
                if hold == 0 or (
                    feedback == "none"
                    and mode == "continuous"
                    and policy.barge_in_threshold is None
                ):
                    buckets[f"b{bias:g}"] = config_buckets[f"b{bias:g}_h{hold}"]
    name = next(iter(results))
    if baseline is None:
        name = "b0_h0" if "b0_h0" in results else name
        baseline = results[name]
    round_end_counts = Counter(
        effective_round_end(r, policy.round_end)
        for r in rows
        if mode == "silero-rounds"
    )
    report = {
        "baseline": str(args.baseline_outcomes or name),
        "scorer": str(args.scorer) if score else "first_confirmed_candidate",
        "event_time": "custom" if score else primary,
        "event_offset_ms": offset,
        "window_ms": None if score else bounds,
        "label_counts": dict(Counter(row["label"] for row in rows)),
        "model": str(args.model),
        "data": str(args.data),
        "bootstrap_draws": args.draws,
        "seed": args.seed,
        "cancel_feedback": feedback,
        "nonidle_min_complete_prob": gate,
        "segment_mode": mode,
        "round_end": next(iter(round_end_counts))
        if len(round_end_counts) == 1
        else ("mixed" if round_end_counts else None),
        "round_end_counts": dict(round_end_counts),
        "hold_scope": policy.hold_scope,
        "reset_on_candidate": policy.reset_on_candidate,
        "finalize_mode": policy.finalize_mode,
        "idle_threshold": policy.idle_threshold
        if policy.finalize_mode == "allowed"
        else None,
        "speaking_source": policy.speaking_source,
        "raw_complete_threshold": policy.raw_complete_threshold,
        "minimal_fsm": policy.minimal_fsm,
        "force_first_nonidle": policy.force_first_nonidle,
        "cancel_while_voiced": policy.cancel_while_voiced,
        "fsm_table": decode.fsm_table if native else None,
        "block_metrics_scope": "recording grid"
        if mode == "continuous"
        else "unaligned round grid; recording block labels not scored",
        "block_metrics_by_bias": buckets,
        "block_metrics_by_config": config_buckets,
        "metrics": paired_summary(results, baseline, args.draws, args.seed),
    }
    if has_intent:
        report["soulx_intent"] = decode.intent
        report["accept_intent_threshold"] = policy.accept_intent_threshold
        report["state_order"] = STATES[:num_states]
        if policy.barge_in_threshold is not None:
            report["confirmation_mode"] = policy.confirmation_mode
            report["barge_in_threshold"] = policy.barge_in_threshold
    if not score:
        report["miss_breakdown"] = {
            k: d["by_clock"][primary]["miss_breakdown"] for k, d in diagnostics.items()
        }
        report["prediction_schema"] = "easyturn_first_event_v1"
        for key, stats in diagnostics.items():
            stats["neg_vs_baseline"] = neg_changes(rows, baseline, results[key])
        report["diagnostics"] = diagnostics
        report["clock_sensitivity_plus_160ms"] = {}
        for name, transitions in clock_changes.items():
            report["clock_sensitivity_plus_160ms"][name] = {
                "changed_recordings": sum(transitions.values()),
                "changes": transitions,
            }
    (outdir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def main(decoder_factory=native_decoder):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto"
    )
    parser.add_argument(
        "--accept-intent-threshold",
        type=float,
        help="Intent needed to acquire on complete. V2 accepts an already held turn regardless of the current score.",
    )
    parser.add_argument("--confirmation-mode", choices=("1","2","3","dyn"), default="1")
    parser.add_argument(
        "--barge-in-threshold",
        type=float,
        help="V2 acquisition on nonidle/incomplete. Either threshold alone also applies to complete. Omit both for ungated decoding.",
    )
    parser.add_argument(
        "--nonidle-min-complete-prob",
        type=float,
        default=TurnOptions.nonidle_min_complete_prob,
        help="Minimum raw P(complete) to apply positive bias when raw argmax is nonidle (default: disabled)",
    )
    parser.add_argument(
        "--segment-mode",
        choices=("continuous", "silero-start", "silero-rounds"),
        default=TurnOptions.segment_mode,
    )
    parser.add_argument(
        "--round-end",
        choices=("silero", "explicit"),
        help="Decoder end policy in silero-rounds (default: inherit each row's round_code_end; untagged: silero)",
    )
    parser.add_argument(
        "--hold-scope",
        choices=("round", "posthoc"),
        help="Recording-level product timer for argmax (posthoc); legacy modes default to round",
    )
    parser.add_argument(
        "--speaking-source",
        choices=("vad", "segment"),
        default=TurnOptions.speaking_source,
    )
    parser.add_argument(
        "--reset-on-candidate",
        action="store_true",
        help="In posthoc silero-rounds, close the decoder round as soon as it emits a finalized complete; keep its product timer",
    )
    parser.add_argument(
        "--trace-blocks",
        action="store_true",
        help="Include decoded GLM input IDs, raw logits, allowed-candidate probabilities and round clocks per block in turn_trace.jsonl",
    )
    parser.add_argument(
        "--finalize-mode",
        choices=("argmax", "raw", "allowed"),
        default=TurnOptions.finalize_mode,
        help="argmax uses unbiased state logits and posthoc hold. raw permits bias and round hold. The v6 nonidle to idle verdict and allowed FSM are five-state only",
    )
    parser.add_argument(
        "--raw-complete-threshold",
        "--complete-threshold",
        type=float,
        help="Inclusive complete threshold while speaking (raw: off by default; allowed: 0.5)",
    )
    parser.add_argument(
        "--idle-threshold",
        type=float,
        default=TurnOptions.idle_threshold,
        help="In allowed mode, map idle at or below this probability to nonidle when not speaking",
    )
    fsm = parser.add_mutually_exclusive_group()
    fsm.add_argument(
        "--fsm-table", type=Path, help="JSON whitelist keyed by the five state names"
    )
    fsm.add_argument(
        "--minimal-fsm",
        action="store_true",
        help="Mask idle→complete and complete→complete",
    )
    parser.add_argument(
        "--force-first-nonidle",
        action="store_true",
        help="Map an idle prediction on the first block of a segment (previous < 0) to nonidle",
    )
    parser.add_argument(
        "--cancel-while-voiced",
        action="store_true",
        help="Cancel a pending complete hold whenever Silero VAD is voiced at or before the deadline",
    )
    parser.add_argument("--bias", nargs="+", type=float, default=[0])
    parser.add_argument("--hold-ms", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--cancel-feedback",
        choices=("incomplete", "nonidle", "none"),
        help="State to feed back on cancellation (round default: incomplete; posthoc and argmax: none)",
    )
    parser.add_argument(
        "--event-time",
        choices=("event", "deadline", "confirmed"),
        help="Primary clock for built-in POS scoring and paired bootstrap (default: confirmed)",
    )
    parser.add_argument(
        "--event-offset-ms",
        type=float,
        default=0,
        help="Calibrate this model’s event clock against legacy fed landmarks; confirmed/deadline clocks stay on the observed audio timeline",
    )
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument(
        "--scorer",
        type=Path,
        help="Python adapter implementing score(row, events) for v4",
    )
    scoring.add_argument(
        "--window-ms",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="Inclusive first-event window relative to speech_end_ms (local archive default: -150 600)",
    )
    parser.add_argument(
        "--silero-jit",
        type=Path,
        help="Local Silero TorchScript for causal 32 ms onset detection",
    )
    parser.add_argument(
        "--baseline-outcomes", type=Path, help="Paired old per-ID outcomes.jsonl"
    )
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        policy = TurnOptions.from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    if (
        args.raw_complete_threshold is not None
        and not 0 <= args.raw_complete_threshold <= 1
    ):
        parser.error("--raw-complete-threshold must be in [0, 1]")
    if not 0 <= args.nonidle_min_complete_prob <= 1:
        parser.error("--nonidle-min-complete-prob must be in [0, 1]")
    if not 0 <= args.idle_threshold <= 1:
        parser.error("--idle-threshold must be in [0, 1]")
    if policy.hold_scope == "posthoc" and args.cancel_feedback not in (None, "none"):
        parser.error("--hold-scope posthoc requires --cancel-feedback none")
    if args.reset_on_candidate and (
        args.segment_mode != "silero-rounds" or policy.hold_scope != "posthoc"
    ):
        parser.error(
            "--reset-on-candidate requires --segment-mode silero-rounds --hold-scope posthoc"
        )
    if args.window_ms and (
        not all(map(math.isfinite, args.window_ms))
        or args.window_ms[0] > args.window_ms[1]
    ):
        parser.error("Invalid evaluation window")
    run(args, decoder_factory(args))


if __name__ == "__main__":
    main()
