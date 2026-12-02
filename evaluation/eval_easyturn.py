from runtime.compat import strict_zip
"""Run closed-loop bias/hold configurations and score paired clips on the confirmation clock."""

import argparse
import json
import math
import tempfile
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from soulx_swift.data import STATES, encode_sequence, row_sequence
from runtime.policy.config import describe as policy_describe
from runtime.policy.config import fingerprint as policy_fingerprint
from runtime.policy.config import load_policy
from runtime.rounds import decode_rounds
from evaluation.turn_diagnostics import (
    annotate_transitions,
    candidate_decisions,
    neg_changes,
    rates,
    source_boundary,
    summarize_recordings,
)
from runtime.turns import COMPLETE, allowed_state_mask, next_states, replay
from runtime.vad_start import round_windows

POS = ("on_time", "early", "miss")
NEG = ("false_interrupt", "correct_hold")
METRICS = ("on_time", "early", "miss", "false_interrupt")


@dataclass
class DecodedClip:
    states: list
    availability_ms: list
    observed_until_ms: float
    decisions: dict
    blocked_nonidle_promotions: list = field(default_factory=list)

    rounds: list = field(default_factory=list)
    suppressed_raw_complete: list = field(default_factory=list)
    notices: list = field(default_factory=list)

    def __iter__(self):
        # Preserve the three-value decoder factory interface.
        return iter((self.states, self.availability_ms, self.observed_until_ms))


class NativeDecoder:
    def __init__(self, args):
        from soulx_swift.model import SoulXQwen3ForStatePrediction

        self.model = (
            SoulXQwen3ForStatePrediction.from_pretrained(args.model, dtype=args.dtype)
            .to(args.device)
            .eval()
        )
        self.nonidle_min_complete_prob = getattr(args, "nonidle_min_complete_prob", 0.0)
        self.policy = getattr(args, "turn_policy", None)
        self.hold_scope = getattr(args, "hold_scope", None)
        self.reset_on_candidate = getattr(args, "reset_on_candidate", None)
        self.round_end = getattr(args, "round_end", None)
        self.mode = getattr(args, "segment_mode", None)
        self.speaking_source = getattr(args, "speaking_source", None)
        self.threshold = getattr(args, "raw_complete_threshold", None)
        if self.policy:
            segment = self.policy["runtime"]["segment"]
            if self.mode is None:
                self.mode = segment["mode"]
            if self.speaking_source is None:
                self.speaking_source = segment["speaking_source"]
            if self.hold_scope is None:
                self.hold_scope = self.policy["runtime"]["events"].get("hold_scope", "round")
            if self.reset_on_candidate is None:
                self.reset_on_candidate = bool(
                    self.policy["runtime"]["events"].get("reset_on_candidate", False)
                )
        self.minimal_fsm = getattr(args, "minimal_fsm", False)
        path = getattr(args, "fsm_table", None)
        self.fsm_table = json.loads(Path(path).read_text()) if path else None
        self.allowed_next = (
            allowed_state_mask(self.fsm_table, args.device) if path else None
        )
        if self.mode is None:
            self.mode = "continuous"
        if self.speaking_source is None:
            self.speaking_source = "vad"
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
            self.mode == "continuous"
            and 3 * len(audio) + 1 > self.model.config.max_position_embeddings
        ):
            raise ValueError(f"{row['id']}: exceeds decoder capacity")
        end = row["observed_until_ms"]
        if not (len(audio) - 1) * 160 < end <= len(audio) * 160 + 40:
            raise ValueError(
                f"{row['id']}: observed audio duration and GLM block count disagree"
            )
        times = row.get("available_ms")
        if times is None:
            times = [min((i + 1) * 160 + 40, end) for i in range(len(audio))]
        return audio, times, end

    def trajectories(self, row, bias, holds, feedback):
        audio, times, end = self.inputs(row)
        marks = row.get("silero_marks")
        if marks is None:
            if self.mode != "continuous" or (
                self.threshold is not None and self.speaking_source == "vad"
            ):
                raise ValueError(
                    f"{row['id']}: causal Silero marks required; prepare WAV with encode_glm --silero-jit"
                )
            marks = [
                {"frame_end_ms": t, "voiced": True, "end": False, "start_ms": None}
                for t in row.get("speech_resumed_ms", [])
            ]

        policy_round_end = (
            self.policy["runtime"]["segment"].get("round_end") if self.policy else None
        )
        round_end = self.round_end or row.get("round_code_end") or policy_round_end or "silero"
        windows = round_windows(marks, end, round_end)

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
            if len(pairs) != math.ceil((stop - origin) / 160):
                raise ValueError(
                    f"{row['id']}: truncated/mismatched GLM round at {origin} ms"
                )
            return pairs, [
                min(origin + (i + 1) * 160 + 40, end) for i in range(len(pairs))
            ]

        for hold in holds:
            yield hold, *self.decode_hold(
                load_blocks, marks, end, bias, hold, feedback, round_end
            )

    def decode_hold(self, load_blocks, marks, end, bias, hold, feedback, round_end=None):
        from soulx_swift.model import NativeBlockDecoder

        policy = deepcopy(self.policy) if self.policy else None
        hold_scope = self.hold_scope
        reset_on_candidate = self.reset_on_candidate
        if policy is not None:
            policy["runtime"]["score"]["complete_bias"]["value"] = float(bias)
            policy["runtime"]["events"]["hold_ms"] = int(hold)
            policy["runtime"]["events"]["cancel_feedback"]["state"] = feedback
            hold_scope = policy["runtime"]["events"].get("hold_scope", "round")
            reset_on_candidate = bool(
                policy["runtime"]["events"].get("reset_on_candidate", False)
            )
        decoder = NativeBlockDecoder(
            self.model,
            bias,
            nonidle_min_complete_prob=self.nonidle_min_complete_prob,
            raw_complete_threshold=self.threshold,
            minimal_fsm=self.minimal_fsm,
            allowed_next=self.allowed_next,
            policy=policy,
        )
        step_decisions, notices = [], []
        steps, events, transitions, rounds = decode_rounds(
            decoder,
            self.mode,
            hold,
            feedback,
            self.speaking_source,
            marks,
            end,
            load_blocks,
            round_end=round_end or self.round_end or "silero",
            policy=policy,
            hold_scope=hold_scope,
            reset_on_candidate=reset_on_candidate,
            decisions=step_decisions,
            notices=notices,
        )
        if not steps:
            return (
                DecodedClip([], [], end, {}, rounds=rounds, notices=notices),
                events,
                transitions,
            )
        prev_column, state_column, raw_column, voice_column, times = strict_zip(
            *steps, strict=True
        )
        previous, states, raw = map(torch.cat, (prev_column, state_column, raw_column))
        speaking = torch.tensor(voice_column, device=states.device)
        if policy is not None:
            decisions = {}
            prevs = previous.tolist()
            for index, decision in enumerate(step_decisions):
                if decision is None:
                    continue
                info = decision.single()
                decisions[index] = {
                    "previous_state_id": int(prevs[index]),
                    "raw_argmax": info["raw_argmax"],
                    "biased_argmax": info["masked_argmax"],
                    "feedback_state_id": info["state"],
                    "zero_bias_state_same_history": None,
                    "bias_changed_decision": None,
                    "used_verdict": "nonidle_to_idle_verdict" in info["overrides"],
                    "raw_logits": decision.raw[0].float().tolist(),
                    "raw_probabilities": decision.raw[0].float().softmax(-1).tolist(),
                    "overrides": info["overrides"],
                }
            blocked, suppressed = [], []
        else:
            options = {
                "speaking": speaking,
                "raw_complete_threshold": self.threshold,
                "minimal_fsm": self.minimal_fsm,
                "allowed_next": self.allowed_next,
            }
            indices = [
                t["trajectory_index"] for t in transitions if t["kind"] == "candidate"
            ]
            decisions = candidate_decisions(
                states,
                raw,
                bias,
                previous=previous,
                indices=indices,
                nonidle_min_complete_prob=self.nonidle_min_complete_prob,
                **options,
            )
            blocked = []
            if self.nonidle_min_complete_prob and bias > 0:
                uniform = next_states(raw, previous, bias, **options)
                blocked = torch.where((uniform == COMPLETE) & (states != COMPLETE))[
                    0
                ].tolist()
            suppressed = []
            if self.threshold is not None:
                ungated = next_states(
                    raw,
                    previous,
                    bias,
                    self.nonidle_min_complete_prob,
                    minimal_fsm=self.minimal_fsm,
                    allowed_next=self.allowed_next,
                )
                suppressed = torch.where((ungated == COMPLETE) & (states != COMPLETE))[
                    0
                ].tolist()
        return (
            DecodedClip(
                states.tolist(),
                list(times),
                end,
                decisions,
                blocked,
                rounds,
                suppressed,
                notices,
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
    np.add.at(confusion, (ref[keep], np.asarray(states)[keep]), 1)


def state_report(confusion):
    return {
        "order": STATES,
        "confusion_true_by_predicted": confusion.tolist(),
        "recall": {
            s: (
                float(confusion[i, i] / confusion[i].sum())
                if confusion[i].sum()
                else None
            )
            for i, s in enumerate(STATES)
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
    policy = getattr(args, "turn_policy", None)
    if policy is not None:
        events = policy["runtime"]["events"]
        args.bias = args.bias if args.bias is not None else [
            policy["runtime"]["score"]["complete_bias"]["value"]
        ]
        args.hold_ms = args.hold_ms if args.hold_ms is not None else [events["hold_ms"]]
        args.window_ms = args.window_ms or policy["scoring"]["window_ms"]
        args.event_time = args.event_time or policy["scoring"]["clock"]
        args.draws = args.draws or policy["scoring"]["bootstrap"]["draws"]
        args.seed = args.seed if args.seed is not None else policy["scoring"]["bootstrap"]["seed"]
    if args.bias is None:
        args.bias = [0.0]
    if args.hold_ms is None:
        args.hold_ms = [0]
    if isinstance(decode, NativeDecoder) and policy is not None:
        segment = policy["runtime"]["segment"]
        decode.policy = policy
        decode.mode = segment["mode"]
        decode.speaking_source = segment["speaking_source"]
        decode.hold_scope = policy["runtime"]["events"].get("hold_scope", "round")
        decode.reset_on_candidate = bool(
            policy["runtime"]["events"].get("reset_on_candidate", False)
        )
    if not all(math.isfinite(b) for b in args.bias) or any(h < 0 for h in args.hold_ms):
        raise ValueError("Invalid bias or hold")
    mode = getattr(args, "segment_mode", "continuous")
    threshold = getattr(args, "raw_complete_threshold", None)
    minimal_fsm = getattr(args, "minimal_fsm", False)
    speaking_source = getattr(args, "speaking_source", "vad")
    alignment = (
        mode != "continuous"
        or threshold is not None
        or minimal_fsm
        or getattr(args, "fsm_table", None) is not None
    )
    if policy is not None:
        events = policy["runtime"]["events"]
        alignment = (
            alignment
            or bool(policy["runtime"]["score"]["confidence_correction"]["enabled"])
            or bool(policy["runtime"]["block"]["mistake_correction"]["enabled"])
            or bool(policy["runtime"]["score"]["fsm"]["table"]["enabled"])
            or events.get("hold_scope", "round") == "posthoc"
            or bool(events.get("reset_on_candidate", False))
            or any(
                cfg.get("enabled")
                for key, cfg in events.items()
                if isinstance(cfg, dict) and key in (
                    "incomplete_wait", "force_idle_reset", "backchannel", "start_guard",
                    "always_idle", "round_resume", "history_reset", "far_field_reset",
                    "single_round",
                )
            )
        )
        mode = decode.mode if isinstance(decode, NativeDecoder) else mode
        speaking_source = (
            decode.speaking_source if isinstance(decode, NativeDecoder) else speaking_source
        )
        need_marks = mode != "continuous" or (
            threshold is not None and speaking_source == "vad"
        )
    need_marks = mode != "continuous" or (
        threshold is not None and speaking_source == "vad"
    )
    if alignment and not isinstance(decode, NativeDecoder):
        raise ValueError("Runtime alignment requires native GLM decoder")
    if args.silero_jit:
        import soundfile as sf

        from runtime.vad_start import silero_timeline

        vad = torch.jit.load(str(args.silero_jit), map_location="cpu").eval()
        for row in rows:
            if (
                "speech_resumed_ms" in row
                and "last_voiced_ms" in row
                and (not need_marks or "silero_marks" in row)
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
            if need_marks and row.get("speech_resumed_ms", onsets) != onsets:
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
    native = isinstance(decode, NativeDecoder)
    gate = getattr(args, "nonidle_min_complete_prob", 0.0)
    if not 0 <= gate <= 1 or (gate and not native):
        raise ValueError(
            "nonidle_min_complete_prob requires a value in [0, 1] and a native decoder when enabled"
        )
    if getattr(args, "cancel_feedback", None):
        feedback = args.cancel_feedback
    elif policy is not None:
        feedback = policy["runtime"]["events"]["cancel_feedback"]["state"]
    else:
        feedback = "incomplete" if native else "none"
    if (
        policy is not None
        and policy["runtime"]["events"].get("hold_scope") == "posthoc"
        and not getattr(args, "cancel_feedback", None)
    ):
        feedback = "none"
    if not native and feedback != "none":
        raise ValueError("Cancel feedback requires a decoder with KV rollback support")
    clock_changes = {}
    diagnostics = {}
    results = {}
    buckets = {}
    config_buckets = {}
    for bias in dict.fromkeys(args.bias):
        confusion = {hold: np.zeros((5, 5), dtype=np.int64) for hold in args.hold_ms}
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
                    if native and (feedback != "none" or alignment)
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
                        "nonidle_min_complete_prob": gate,
                        "blocked_nonidle_promotions": clip.blocked_nonidle_promotions,
                        "rounds": clip.rounds,
                        "suppressed_raw_complete": clip.suppressed_raw_complete,
                        "notices": clip.notices,
                        **({"blocks": clip.decisions} if getattr(args, "trace_blocks", False) else {}),
                        "transitions": transitions,
                    }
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
                            row, events, bounds, offset_ms=offset + 160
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
            if 0 in paths:
                diagnostics[name]["neg_vs_same_bias_h0"] = neg_changes(
                    rows, results[f"b{bias:g}_h0"], results[name]
                )
        for hold, matrix in confusion.items():
            if matrix.sum():
                config_buckets[f"b{bias:g}_h{hold}"] = state_report(matrix)
                if hold == 0 or (feedback == "none" and mode == "continuous"):
                    buckets[f"b{bias:g}"] = config_buckets[f"b{bias:g}_h{hold}"]
    name = next(iter(results))
    if baseline is None:
        name = "b0_h0" if "b0_h0" in results else name
        baseline = results[name]
    report = {
        "baseline": str(args.baseline_outcomes or name),
        "scorer": str(args.scorer) if score else "first_confirmed_candidate",
        "event_time": "custom" if score else primary,
        "event_offset_ms": offset,
        "window_ms": None if score else bounds,
        "label_counts": dict(Counter(row["label"] for row in rows)),
        "turn_policy": policy_describe(policy) if policy is not None else None,
        "turn_policy_fingerprint": policy_fingerprint(policy) if policy is not None else None,
        "model": str(args.model),
        "data": str(args.data),
        "bootstrap_draws": args.draws,
        "seed": args.seed,
        "cancel_feedback": feedback,
        "nonidle_min_complete_prob": gate,
        "segment_mode": mode,
        "round_end": getattr(args, "round_end", "silero"),
        "speaking_source": speaking_source,
        "raw_complete_threshold": threshold,
        "minimal_fsm": minimal_fsm,
        "fsm_table": decode.fsm_table if native else None,
        "block_metrics_scope": "recording grid"
        if mode == "continuous"
        else "unaligned round grid; recording block labels not scored",
        "block_metrics_by_bias": buckets,
        "block_metrics_by_config": config_buckets,
        "metrics": paired_summary(results, baseline, args.draws, args.seed),
        "rates": {name: rates(list(results[name].values())) for name in results},
    }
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
        "--turn-config",
        type=Path,
        help="JSON turn policy (score/block/events/segment/scoring switches)",
    )
    parser.add_argument(
        "--preset",
        choices=("v7", "upstream_261201", "soulx_online", "soulx_official_eval", "streaming_rt"),
        help="Named policy preset from runtime.policy.config",
    )
    parser.add_argument(
        "--complete-threshold",
        type=float,
        help="Complete-confidence threshold: confidence gate if enabled, else raw complete gate",
    )
    parser.add_argument(
        "--idle-threshold",
        type=float,
        help="In finalize=allowed, weak idle probability threshold (default 0.75)",
    )
    parser.add_argument(
        "--finalize-mode",
        choices=("raw", "allowed"),
        help="raw = v6 verdict; allowed = FSM-aware argmax + confidence fallback",
    )
    parser.add_argument(
        "--force-first-nonidle",
        action="store_true",
        help="Rewrite the first block after segment start from idle to nonidle",
    )
    parser.add_argument(
        "--cancel-while-voiced",
        action="store_true",
        help="Cancel pending candidates while Silero is voiced, not only on onset",
    )
    parser.add_argument(
        "--hold-scope",
        choices=("round", "posthoc"),
        help="Hold timer scope: round (v6) or posthoc (recording-level)",
    )
    parser.add_argument(
        "--reset-on-candidate",
        action="store_true",
        help="End the decoder round as soon as a non-warmup complete is finalized",
    )
    parser.add_argument(
        "--trace-blocks",
        action="store_true",
        help="Include per-block decision records in turn_trace.jsonl",
    )
    parser.add_argument(
        "--nonidle-min-complete-prob",
        type=float,
        default=0.0,
        help="Minimum raw P(complete) to apply positive bias when raw argmax is nonidle (default: disabled)",
    )
    parser.add_argument(
        "--segment-mode",
        choices=("continuous", "silero-start", "silero-rounds"),
        default=None,
    )
    parser.add_argument(
        "--round-end",
        choices=("silero", "explicit"),
        default=None,
        help="In silero-rounds, end on observed VAD silence or wait for confirmation/explicit end",
    )
    parser.add_argument("--speaking-source", choices=("vad", "segment"), default=None)
    parser.add_argument(
        "--raw-complete-threshold",
        type=float,
        help="While speaking, map raw complete at or below this raw probability to nonidle",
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
    parser.add_argument("--bias", nargs="+", type=float, default=None)
    parser.add_argument("--hold-ms", nargs="+", type=int, default=None)
    parser.add_argument(
        "--cancel-feedback",
        choices=("incomplete", "nonidle", "none"),
        help="State to feed back on speech cancellation (GLM default: incomplete; none: old output-only hold)",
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
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if (
        args.raw_complete_threshold is not None
        and not 0 <= args.raw_complete_threshold <= 1
    ):
        parser.error("--raw-complete-threshold must be in [0, 1]")
    if args.complete_threshold is not None and not 0 <= args.complete_threshold <= 1:
        parser.error("--complete-threshold must be in [0, 1]")
    if args.idle_threshold is not None and not 0 <= args.idle_threshold <= 1:
        parser.error("--idle-threshold must be in [0, 1]")
    if not 0 <= args.nonidle_min_complete_prob <= 1:
        parser.error("--nonidle-min-complete-prob must be in [0, 1]")
    if args.window_ms and (
        not all(map(math.isfinite, args.window_ms))
        or args.window_ms[0] > args.window_ms[1]
    ):
        parser.error("Invalid evaluation window")
    policy = load_policy(args.turn_config, args.preset)
    if args.finalize_mode == "allowed":
        policy["runtime"]["block"]["nonidle_to_idle_verdict"]["enabled"] = False
        policy["runtime"]["score"]["confidence_correction"]["enabled"] = True
        policy["runtime"]["score"]["confidence_correction"]["complete_max_prob"] = 0.5
    elif args.finalize_mode == "raw":
        policy["runtime"]["block"]["nonidle_to_idle_verdict"]["enabled"] = True
        policy["runtime"]["score"]["confidence_correction"]["enabled"] = False
    if args.complete_threshold is not None:
        if policy["runtime"]["score"]["confidence_correction"]["enabled"]:
            policy["runtime"]["score"]["confidence_correction"][
                "complete_max_prob"
            ] = args.complete_threshold
        else:
            policy["runtime"]["block"]["raw_complete_gate"]["enabled"] = True
            policy["runtime"]["block"]["raw_complete_gate"][
                "max_raw_complete_prob"
            ] = args.complete_threshold
    if args.idle_threshold is not None:
        policy["runtime"]["score"]["confidence_correction"]["idle_max_prob"] = args.idle_threshold
    if args.force_first_nonidle:
        policy["runtime"]["block"]["force_first_nonidle"]["enabled"] = True
    if args.cancel_while_voiced:
        policy["runtime"]["events"]["cancel"]["while_voiced"] = True
    if args.hold_scope:
        policy["runtime"]["events"]["hold_scope"] = args.hold_scope
        if args.hold_scope == "posthoc" and not args.cancel_feedback:
            policy["runtime"]["events"]["cancel_feedback"]["state"] = "none"
    if args.reset_on_candidate:
        policy["runtime"]["events"]["reset_on_candidate"] = True
    if args.raw_complete_threshold is not None:
        policy["runtime"]["block"]["raw_complete_gate"]["enabled"] = True
        policy["runtime"]["block"]["raw_complete_gate"][
            "max_raw_complete_prob"
        ] = args.raw_complete_threshold
    if args.minimal_fsm:
        policy["runtime"]["score"]["fsm"]["minimal"]["enabled"] = True
        policy["runtime"]["score"]["fsm"]["table"]["enabled"] = False
    if args.fsm_table:
        policy["runtime"]["score"]["fsm"]["table"]["enabled"] = True
        policy["runtime"]["score"]["fsm"]["table"]["allowed"] = json.loads(
            args.fsm_table.read_text()
        )
        policy["runtime"]["score"]["fsm"]["minimal"]["enabled"] = False
    if args.segment_mode:
        policy["runtime"]["segment"]["mode"] = args.segment_mode.replace("-", "_")
    if args.speaking_source:
        policy["runtime"]["segment"]["speaking_source"] = args.speaking_source
    if args.round_end:
        policy["runtime"]["segment"]["round_end"] = args.round_end
    if args.cancel_feedback:
        policy["runtime"]["events"]["cancel_feedback"]["state"] = args.cancel_feedback
    policy["scoring"]["evaluate_cli"]["max_length"] = policy["scoring"]["evaluate_cli"].get(
        "max_length", 2048
    )
    from runtime.policy.config import validate_policy

    args.turn_policy = validate_policy(policy)
    if args.draws is None:
        args.draws = args.turn_policy["scoring"]["bootstrap"]["draws"]
    if args.seed is None:
        args.seed = args.turn_policy["scoring"]["bootstrap"]["seed"]
    run(args, decoder_factory(args))


if __name__ == "__main__":
    main()
