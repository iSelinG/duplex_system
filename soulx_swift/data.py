"""The existing woASR grammar, with native input IDs and five-class labels."""

import re

STATES = ("idle", "nonidle", "complete", "incomplete", "backchannel")
STATE_TOKENS = tuple(f"<|user_{name}|>" for name in STATES)
HEADER = ("<|task_duplex_predict|>", "<|punctuation_off|>")
UNKNOWN_STATE = "<|padding|>"
TOKEN_RE = re.compile(r"<\|[^<>|]+\|>")
AUDIO_RE = re.compile(r"<\|(?:glm_)?audio_(\d+)\|>")


def token_id(tokenizer, token):
    ids = tokenizer.encode(token, add_special_tokens=False)
    if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != token:
        raise ValueError(f"{token!r} must be one registered token")
    return ids[0]


def audio_prefix(tokenizer, size, requested=None):
    vocab = tokenizer.get_vocab()
    if requested is not None:
        return requested
    complete = [
        prefix
        for prefix in ("audio", "glm_audio")
        if all(f"<|{prefix}_{i}|>" in vocab for i in range(size))
    ]
    if len(complete) > 1:
        raise ValueError("Both audio token families exist; choose --audio-prefix")
    if complete:
        return complete[0]
    present = [
        prefix for prefix in ("audio", "glm_audio") if f"<|{prefix}_0|>" in vocab
    ]
    if len(present) > 1:
        raise ValueError("Ambiguous partial audio vocabulary; choose --audio-prefix")
    return present[0] if present else "audio"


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
        "block_seconds": 0.16,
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


def encode_sequence(
    sequence, layout, max_length=None, strip_asr=True, block_loss_mask=None
):
    """Validate the entire sample before truncating to complete 160 ms blocks.

    Input states are native tokenizer IDs; target states are classes 0..4.
    Labels are unshifted. The causal shift happens exactly once in the loss.
    """
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string")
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
