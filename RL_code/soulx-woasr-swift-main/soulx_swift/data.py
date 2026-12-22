"""The existing woASR grammar, with native input IDs and five-class labels."""

import json
import math
import os
import re
from pathlib import Path

import torch

from .block_clock import BLOCK_MS

STATES = ("idle", "nonidle", "complete", "incomplete", "backchannel")
IDLE_CLASS, NONIDLE_CLASS, COMPLETE_CLASS, INCOMPLETE_CLASS, BACKCHANNEL_CLASS = range(
    len(STATES)
)
STATE_TOKENS = tuple(f"<|user_{name}|>" for name in STATES)
HEADER = ("<|task_duplex_predict|>", "<|punctuation_off|>")
UNKNOWN_STATE = "<|padding|>"
TOKEN_RE = re.compile(r"<\|[^<>|]+\|>")
AUDIO_RE = re.compile(r"<\|(?:glm_)?audio_(\d+)\|>")

DEFAULT_HISTORY = {
    "bc_prefix_nonidle_prob": 0.0,
    "bc_prefix_max_blocks": 0,
    "bc_boundary_extend": False,
}


def validate_history_config(config=None):
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise TypeError("History config must be a mapping")
    unknown = set(config) - set(DEFAULT_HISTORY)
    if unknown:
        raise ValueError(f"Unknown history options: {sorted(unknown)}")
    result = {**DEFAULT_HISTORY, **config}
    prob = result["bc_prefix_nonidle_prob"]
    if (
        isinstance(prob, bool)
        or not isinstance(prob, (int, float))
        or not math.isfinite(prob)
        or not 0.0 <= prob <= 1.0
    ):
        raise ValueError("bc_prefix_nonidle_prob must be a finite number in [0, 1]")
    result["bc_prefix_nonidle_prob"] = float(prob)
    max_blocks = result["bc_prefix_max_blocks"]
    if (
        isinstance(max_blocks, bool)
        or not isinstance(max_blocks, int)
        or max_blocks < 0
    ):
        raise ValueError("bc_prefix_max_blocks must be a nonnegative integer")
    if not isinstance(result["bc_boundary_extend"], bool):
        raise ValueError("bc_boundary_extend must be a boolean")
    return result


def _parse_env_bool(value, name):
    norm = value.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be 0/1 or true/false, got {value!r}")


def history_config_from_env(base=None, env=None):
    env = os.environ if env is None else env
    cfg = validate_history_config(base)
    path = env.get("SOULX_HISTORY_CONFIG", "").strip()
    if path:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("SOULX_HISTORY_CONFIG must contain a JSON object")
        cfg = validate_history_config({**cfg, **loaded})
    overrides = {}
    if env.get("BC_PREFIX_NONIDLE_PROB", "").strip() != "":
        try:
            overrides["bc_prefix_nonidle_prob"] = float(env["BC_PREFIX_NONIDLE_PROB"])
        except ValueError as exc:
            raise ValueError("Invalid BC_PREFIX_NONIDLE_PROB") from exc
    if env.get("BC_PREFIX_MAX_BLOCKS", "").strip() != "":
        raw = env["BC_PREFIX_MAX_BLOCKS"].strip()
        if not re.fullmatch(r"[+-]?\d+", raw):
            raise ValueError("Invalid BC_PREFIX_MAX_BLOCKS")
        overrides["bc_prefix_max_blocks"] = int(raw)
    if env.get("BC_BOUNDARY_EXTEND", "").strip() != "":
        overrides["bc_boundary_extend"] = _parse_env_bool(
            env["BC_BOUNDARY_EXTEND"], "BC_BOUNDARY_EXTEND"
        )
    return validate_history_config({**cfg, **overrides}) if overrides else cfg


def token_id(tokenizer, token):
    ids = tokenizer.encode(token, add_special_tokens=False)
    if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != token:
        raise ValueError(f"{token!r} must be one registered token")
    return ids[0]


def audio_families(vocab, size):
    """Existing code index -> native token ID, including partial families."""
    return {
        prefix: {
            i: vocab[token]
            for i in range(size)
            if (token := f"<|{prefix}_{i}|>") in vocab
        }
        for prefix in ("audio", "glm_audio")
    }


def choose_audio_prefix(families, size):
    complete = [prefix for prefix, ids in families.items() if len(ids) == size]
    if len(complete) > 1:
        raise ValueError("Both audio token families exist; choose --audio-prefix")
    if complete:
        return complete[0]
    present = [prefix for prefix, ids in families.items() if ids]
    if len(present) > 1:
        raise ValueError("Ambiguous partial audio vocabulary; choose --audio-prefix")
    return present[0] if present else "audio"


def audio_prefix(tokenizer, size, requested=None):
    return requested or choose_audio_prefix(
        audio_families(tokenizer.get_vocab(), size), size
    )


def make_layout(tokenizer, codebook_size, prefix=None):
    prefix = audio_prefix(tokenizer, codebook_size, prefix)
    layout = {
        "version": 1,
        "audio_token_prefix": prefix,
        "audio_source": "glm4_voice_whisper_vq",
        "codebook_size": codebook_size,
        "audio_token_ids": [
            token_id(tokenizer, f"<|{prefix}_{i}|>") for i in range(codebook_size)
        ],
        "header_token_ids": [token_id(tokenizer, token) for token in HEADER],
        "state_token_ids": [token_id(tokenizer, token) for token in STATE_TOKENS],
        "states": list(STATES),
        "tokens_per_block": 2,
        "block_seconds": BLOCK_MS / 1000,
    }
    ids = (
        layout["audio_token_ids"]
        + layout["header_token_ids"]
        + layout["state_token_ids"]
    )
    if len(set(ids)) != len(ids):
        raise ValueError("Audio, header and state token IDs must be distinct")
    if UNKNOWN_STATE in tokenizer.get_vocab():
        unknown_id = token_id(tokenizer, UNKNOWN_STATE)
        if unknown_id in ids or unknown_id == tokenizer.pad_token_id:
            raise ValueError(
                "Unknown-state placeholder must differ from sequence padding and real states"
            )
        layout["unknown_state_token_id"] = unknown_id
    return layout


def extend_bc_pause_boundaries(input_ids, labels, layout):
    """Promote the first silent IDLE block after a standalone BC run to BACKCHANNEL."""
    if len(labels) < 5 or (len(labels) - 2) % 3:
        raise ValueError("Expected header + N complete audio/audio/state blocks")
    block_count = (len(labels) - 2) // 3
    bc_token_id = layout["state_token_ids"][BACKCHANNEL_CLASS]
    k = 0
    while k < block_count:
        if labels[4 + 3 * k] != BACKCHANNEL_CLASS:
            k += 1
            continue
        end_k = k
        while (
            end_k + 1 < block_count
            and labels[4 + 3 * (end_k + 1)] == BACKCHANNEL_CLASS
        ):
            end_k += 1
        next_k = end_k + 1
        after_k = end_k + 2
        if (
            next_k < block_count
            and labels[4 + 3 * next_k] == IDLE_CLASS
            and (
                after_k >= block_count
                or labels[4 + 3 * after_k] in (IDLE_CLASS, -100)
            )
        ):
            pos = 4 + 3 * next_k
            labels[pos] = BACKCHANNEL_CLASS
            input_ids[pos] = bc_token_id
        k = end_k + 2


def perturb_bc_history(input_ids, layout, history_config=None, *, generator=None):
    """Stochastically replace a strict prefix of standalone BC history tokens with nonidle.

    Only input history slots (`input_ids`) are modified; target `labels` remain
    BACKCHANNEL so the model learns closed-loop recovery (`nonidle -> backchannel`)
    without ever introducing an invalid `nonidle -> idle` transition.
    """
    if input_ids.ndim != 2:
        raise ValueError("Expected 2D input_ids [B, T]")
    cfg = validate_history_config(history_config)
    prob = cfg["bc_prefix_nonidle_prob"]
    if prob <= 0.0 or input_ids.numel() == 0:
        return input_ids
    state_ids = layout["state_token_ids"]
    nonidle_id = state_ids[NONIDLE_CLASS]
    bc_id = state_ids[BACKCHANNEL_CLASS]
    ordinary_speech_ids = {
        state_ids[NONIDLE_CLASS],
        state_ids[COMPLETE_CLASS],
        state_ids[INCOMPLETE_CLASS],
    }
    has_bc = (input_ids == bc_id).any(dim=1)
    if not has_bc.any():
        return input_ids
    max_blocks = cfg["bc_prefix_max_blocks"]
    row_indices = has_bc.nonzero(as_tuple=True)[0].tolist()
    selected_rows = input_ids[row_indices].detach().cpu().tolist()
    modified = False
    for row in selected_rows:
        seq_len = len(row)
        bc_positions = [pos for pos, tok in enumerate(row) if tok == bc_id]
        idx = 0
        while idx < len(bc_positions):
            run_end = idx
            while (
                run_end + 1 < len(bc_positions)
                and bc_positions[run_end + 1] - bc_positions[run_end] == 3
            ):
                run_end += 1
            run = bc_positions[idx : run_end + 1]
            idx = run_end + 1
            if len(run) < 2:
                continue
            next_pos = run[-1] + 3
            if next_pos < seq_len and row[next_pos] in ordinary_speech_ids:
                # Preserve bc_prefix spans (`BC -> nonidle`), which continue into ordinary speech.
                continue
            draw = float(torch.rand((), generator=generator).item())
            if draw >= prob:
                continue
            limit = len(run) - 1 if max_blocks == 0 else min(len(run) - 1, max_blocks)
            if limit < 1:
                continue
            prefix_len = int(
                torch.randint(1, limit + 1, (1,), generator=generator).item()
            )
            for pos in run[:prefix_len]:
                row[pos] = nonidle_id
            modified = True
    if not modified:
        return input_ids
    out = input_ids.clone()
    out[row_indices] = torch.tensor(
        selected_rows, dtype=input_ids.dtype, device=input_ids.device
    )
    return out


def encode_sequence(
    sequence,
    layout,
    max_length=None,
    strip_asr=True,
    block_loss_mask=None,
    *,
    bc_boundary_extend=False,
):
    """Validate the entire sample before truncating to complete 160 ms blocks.

    Input states are native tokenizer IDs; target states are classes 0..4.
    Labels are unshifted. The causal shift happens exactly once in the loss.
    """
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string")
    if not isinstance(bc_boundary_extend, bool):
        raise TypeError("bc_boundary_extend must be a boolean")
    tokens = TOKEN_RE.findall(sequence)
    if strip_asr:
        tokens = [
            t
            for t in tokens
            if t not in {"<|begin_of_sentence|>", "<|end_of_sentence|>"}
        ]
    elif "".join(tokens) != sequence:
        raise ValueError("woASR input cannot contain text or whitespace")
    if len(tokens) < 5 or tuple(tokens[:2]) != HEADER or (len(tokens) - 2) % 3:
        raise ValueError("Expected header + N complete audio/audio/state blocks")
    block_count = (len(tokens) - 2) // 3
    if block_loss_mask is not None and (
        len(block_loss_mask) != block_count
        or any(type(v) is not int or v not in (0, 1) for v in block_loss_mask)
    ):
        raise ValueError(
            "block_loss_mask must contain exactly one 0/1 integer per block"
        )
    input_ids = list(layout["header_token_ids"])
    labels = [-100, -100]
    for start in range(2, len(tokens), 3):
        for token in tokens[start : start + 2]:
            match = AUDIO_RE.fullmatch(token)
            if not match or int(match[1]) >= layout["codebook_size"]:
                raise ValueError(f"Invalid GLM/WhisperVQ code: {token}")
            input_ids.append(layout["audio_token_ids"][int(match[1])])
            labels.append(-100)
        state = tokens[start + 2]
        if block_loss_mask is not None and bool(block_loss_mask[(start - 2) // 3]) != (
            state != UNKNOWN_STATE
        ):
            raise ValueError(
                "Masked state inputs must be <|padding|>; do not feed rejected labels into history"
            )
        if state == UNKNOWN_STATE:
            if "unknown_state_token_id" not in layout:
                raise ValueError(
                    "Model lacks unknown_state_token_id; re-export it to use masked labels"
                )
            input_ids.append(layout["unknown_state_token_id"])
            labels.append(-100)
            continue
        try:
            target = STATE_TOKENS.index(tokens[start + 2])
        except ValueError as exc:
            raise ValueError(f"Invalid state: {tokens[start + 2]}") from exc
        input_ids.append(layout["state_token_ids"][target])
        labels.append(target)
    if bc_boundary_extend:
        extend_bc_pause_boundaries(input_ids, labels, layout)
    if max_length is not None:
        if max_length < 5:
            raise ValueError("max_length must be >= 5")
        end = 2 + 3 * ((max_length - 2) // 3)
        input_ids, labels = input_ids[:end], labels[:end]
    return {"input_ids": input_ids, "labels": labels}


def row_sequence(row):
    if "sequence" in row:
        return row["sequence"]
    if "messages" not in row and "text" in row:
        return row["text"]
    messages = row.get("messages", [])
    if len(messages) != 1 or messages[0].get("role") != "assistant":
        raise ValueError("Expected sequence, text, or one assistant message")
    return messages[0]["content"]


def full_vocab_labels(encoded, layout):
    """Use native IDs for header and trusted states, masking audio and unknown slots."""
    labels = [*layout["header_token_ids"], *([-100] * (len(encoded["labels"]) - 2))]
    labels[0] = -100  # No prediction precedes the first header.
    for pos, target in enumerate(encoded["labels"]):
        if target != -100:
            labels[pos] = layout["state_token_ids"][target]
    return labels


def lm_layout(tokenizer, config, size=16384):
    if config.model_type != "qwen3" or "SoulXQwen3ForStatePrediction" in (
        config.architectures or []
    ):
        raise ValueError(
            "duplex_pure_ce requires the original full-vocabulary Qwen3 causal LM"
        )
    prefix = "glm_audio" if "<|glm_audio_0|>" in tokenizer.get_vocab() else "audio"
    layout = make_layout(tokenizer, size, prefix)
    used = (
        layout["audio_token_ids"]
        + layout["header_token_ids"]
        + layout["state_token_ids"]
    )
    if "unknown_state_token_id" in layout:
        used.append(layout["unknown_state_token_id"])
    if max(used) >= config.vocab_size:
        raise ValueError("state_llm tokenizer IDs exceed its saved embedding/head size")
    return layout
