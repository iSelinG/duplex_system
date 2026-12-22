"""Bake GLM WhisperVQ codebook -> projector into Qwen3's input table once."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import (
    HEADER,
    STATE_TOKENS,
    UNKNOWN_STATE,
    audio_families,
    choose_audio_prefix,
    make_layout,
    token_id,
    validate_history_config,
)
from .loss import validate_loss_config
from .model import SoulXQwen3ForStatePrediction


class EncoderProjector(nn.Module):
    """Same three linear layers and ReLUs as the legacy state model."""

    def __init__(self, audio_dim, llm_dim, hidden_dim=2048):
        super().__init__()
        self.linear1 = nn.Linear(audio_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu2 = nn.ReLU()
        self.linear3 = nn.Linear(hidden_dim, llm_dim)

    def forward(self, x):
        return self.linear3(self.relu2(self.linear2(self.relu1(self.linear1(x)))))


def load_tensor_state(path):
    path = Path(path)
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as f:
            return {key: f.get_tensor(key) for key in f.keys()}  # noqa: SIM118 -- safe_open is not a dict
    # Do not silently unpickle arbitrary Python objects in Lightning metadata.
    state = torch.load(path, map_location="cpu", weights_only=True)
    return (
        state.get("state_dict", state)
        if isinstance(state, dict)
        else {"codebook.weight": state}
    )


def load_codebook(path, key=None, *, state=None, return_key=False):
    """Load either HF or legacy GLM codebook naming, respecting explicit keys."""
    path = Path(path)
    candidates = [key] if key else ["codebook.weight", "glm_tokenizer.codebook.weight"]

    def resolve(keys):
        matches = [name for name in candidates if name in keys]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one codebook key {candidates} in {path}, found {matches}"
            )
        return matches[0]

    if path.is_dir():
        index_path = path / "model.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text())["weight_map"]
            key = resolve(index)
            path = path / index[key]
        else:
            path = path / (
                "model.safetensors"
                if (path / "model.safetensors").exists()
                else "pytorch_model.bin"
            )
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as f:
            key = key or resolve(f.keys())
            value = f.get_tensor(key)
    else:
        state = state if state is not None else load_tensor_state(path)
        key = resolve(state)
        value = state[key]
    if value.ndim != 2 or not torch.isfinite(value).all():
        raise ValueError("Codebook must be a finite [codes, audio_dim] tensor")
    return (value.float(), key) if return_key else value.float()


def load_projector(state, audio_dim, llm_dim, prefix="audio_projector."):
    keys = {
        key[len(prefix) :]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    if not keys:
        # A standalone EncoderProjector.state_dict() is also supported.
        keys = state
    if "linear1.weight" not in keys:
        raise ValueError(f"No projector weights found under {prefix!r}")
    projector = EncoderProjector(audio_dim, llm_dim, keys["linear1.weight"].shape[0])
    projector.load_state_dict(keys, strict=True)
    return projector.eval()


def restore_backbone(base, checkpoint, lora_alpha=None):
    """Load a full legacy Lightning state, merging its optional LoRA adapter."""
    state = {
        key[4:]: value for key, value in checkpoint.items() if key.startswith("llm.")
    }
    if not state:
        raise ValueError("--soulx-checkpoint must contain llm.* backbone weights")
    lora_keys = [key for key in state if ".lora_A.default.weight" in key]
    if lora_keys:
        if lora_alpha is None:
            raise ValueError(
                "Legacy LoRA checkpoint requires its original --lora-alpha (e.g. 64)"
            )
        from peft import LoraConfig, get_peft_model

        ranks = {state[key].shape[0] for key in lora_keys}
        if len(ranks) != 1:
            raise ValueError(
                "Mixed-rank LoRA requires exporting a merged HF backbone first"
            )
        targets = [
            key.removeprefix("base_model.model.").split(".lora_A.")[0]
            for key in lora_keys
        ]
        base = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=ranks.pop(),
                lora_alpha=lora_alpha,
                target_modules=targets,
                lora_dropout=0.0,
            ),
        )
        base.load_state_dict(state, strict=True)
        base = base.merge_and_unload(safe_merge=True)
    else:
        base.load_state_dict(state, strict=True)
    return base


@torch.no_grad()
def bake_embeddings(model, codebook, projector, audio_ids, batch_size=1024):
    if batch_size < 1 or len(audio_ids) != codebook.shape[0]:
        raise ValueError("Invalid projection batch size or codebook/token mapping")
    projector.eval()
    table = model.get_input_embeddings().weight
    device = next(projector.parameters()).device
    max_error = 0.0
    for start in range(0, len(audio_ids), batch_size):
        projected = projector(codebook[start : start + batch_size].to(device))
        if not torch.isfinite(projected).all():
            raise ValueError("Projector produced non-finite embeddings")
        ids = torch.tensor(audio_ids[start : start + batch_size], device=table.device)
        values = projected.to(table)
        if not torch.isfinite(values).all():
            raise ValueError("Projected embedding overflows the export dtype")
        table.index_copy_(0, ids, values)
        max_error = max(
            max_error,
            (table[ids].float().cpu() - projected.float().cpu()).abs().max().item(),
        )
    return max_error


def tensor_digest(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().float().contiguous().numpy().tobytes()
    ).hexdigest()


def backbone_audio_families(path, override, config, size, input_families):
    saved = getattr(config, "soulx_layout", None) or {}
    if saved.get("audio_token_ids"):
        return {
            saved.get("audio_token_prefix", "saved_layout"): dict(
                enumerate(saved["audio_token_ids"])
            )
        }
    if not override or Path(override).resolve() == path.resolve():
        return input_families
    # A weights-only backbone may have no tokenizer to compare with the override.
    if any(
        (path / name).is_file()
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json")
    ):
        original = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return audio_families(original.get_vocab(), size)
    return {}


def audio_id_ranges(families):
    return {
        name: {
            "count": len(known),
            "id_range": [min(known.values()), max(known.values())],
        }
        for name, known in families.items()
        if known
    }


def prepare(args):
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite nonempty output: {output}")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        getattr(args, "tokenizer", None) or args.model, local_files_only=True
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float32
    )
    if base.config.model_type != "qwen3":
        raise ValueError("This converter supports dense Qwen3 only")
    legacy = load_tensor_state(args.soulx_checkpoint) if args.soulx_checkpoint else None
    shared = (
        legacy
        if legacy is not None
        and Path(args.soulx_checkpoint).resolve() == Path(args.glm_tokenizer).resolve()
        else None
    )
    codebook, codebook_key = load_codebook(
        args.glm_tokenizer, args.codebook_key, state=shared, return_key=True
    )
    size = codebook.shape[0]
    base_rows = base.get_input_embeddings().num_embeddings
    vocab = tokenizer.get_vocab()
    families = audio_families(vocab, size)
    override = getattr(args, "tokenizer", None)
    backbone_families = backbone_audio_families(
        Path(args.model), override, base.config, size, families
    )
    prefix = getattr(args, "audio_prefix", None) or choose_audio_prefix(families, size)
    placeholder = UNKNOWN_STATE
    # A pre-existing FIM padding row avoids appending the missing-state
    # symbol after a large unused tokenizer suffix.
    if (
        UNKNOWN_STATE not in vocab
        and len(tokenizer) > base_rows
        and 0 <= vocab.get("<|fim_pad|>", -1) < base_rows
        and vocab["<|fim_pad|>"] not in (tokenizer.pad_token_id, tokenizer.eos_token_id)
    ):
        placeholder = "<|fim_pad|>"
    tokenizer.add_tokens(
        list(HEADER + STATE_TOKENS) + [placeholder], special_tokens=True
    )
    tokenizer.add_tokens([f"<|{prefix}_{i}|>" for i in range(size)])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    layout = make_layout(tokenizer, size, prefix)
    if placeholder != UNKNOWN_STATE:
        layout["unknown_state_token_id"] = token_id(tokenizer, placeholder)
        layout["unknown_state_input_token"] = placeholder
    used_ids = (
        layout["audio_token_ids"]
        + layout["header_token_ids"]
        + layout["state_token_ids"]
        + [layout["unknown_state_token_id"], tokenizer.pad_token_id]
    )
    required = max(base_rows, max(used_ids) + 1)
    ids = layout["audio_token_ids"]
    if not getattr(args, "allow_new_audio_family", False):
        other_families = [
            name for name, known in families.items() if name != prefix and known
        ]
        reason = None
        if other_families and len(families[prefix]) < size:
            reason = f"would add {prefix} tokens alongside existing {', '.join(other_families)}"
        elif legacy is None:
            # Prefer a complete original mapping over an incidental partial match.
            resident = [
                f
                for f in backbone_families.values()
                if any(row < base_rows for row in f.values())
            ]
            candidates = [f for f in resident if len(f) == size] or resident
            if candidates and not any(
                all(i < size and ids[i] == row for i, row in f.items())
                for f in candidates
            ):
                reason = (
                    "selected tokenizer remaps the backbone's existing audio token IDs"
                )
        if reason:
            raise ValueError(
                f"{reason} (input embedding rows {base_rows} -> {required}). "
                "Reuse the original tokenizer/audio prefix, or explicitly pass --allow-new-audio-family."
            )
    legacy_rows = None
    if legacy is not None:
        ref = (
            getattr(args, "legacy_tokenizer", None)
            or Path(args.soulx_checkpoint).parent
        )
        if not any(
            (Path(ref) / name).is_file()
            for name in ("tokenizer_config.json", "tokenizer.json")
        ):
            raise ValueError(
                "Supply --legacy-tokenizer pointing to the tokenizer saved with state_llm"
            )
        original = AutoTokenizer.from_pretrained(ref, local_files_only=True)
        original_families = audio_families(original.get_vocab(), size)
        # Original state_llm uses glm_audio when that family is present.
        legacy_prefix = (
            "glm_audio"
            if original_families["glm_audio"]
            else choose_audio_prefix(original_families, size)
        )
        expected = make_layout(original, size, legacy_prefix)
        for field in (
            "audio_token_ids",
            "header_token_ids",
            "state_token_ids",
            "unknown_state_token_id",
        ):
            if field in expected and expected[field] != layout[field]:
                raise ValueError(
                    f"Legacy tokenizer mismatch in {field}; use the original state_llm tokenizer"
                )
        rows = {
            v.shape[0]
            for k, v in legacy.items()
            if k.startswith("llm.") and k.endswith("embed_tokens.weight")
        }
        if len(rows) != 1 or max(
            expected["header_token_ids"] + expected["state_token_ids"]
        ) >= next(iter(rows)):
            raise ValueError(
                "Legacy checkpoint embedding table does not cover its header and state rows"
            )
        legacy_rows = rows.pop()
        if base_rows != legacy_rows:
            base.resize_token_embeddings(legacy_rows, mean_resizing=False)
        base = restore_backbone(base, legacy, args.lora_alpha)
        required = max(required, legacy_rows)
    if required != base.get_input_embeddings().num_embeddings:
        base.resize_token_embeddings(required, mean_resizing=False)
    base.config.pad_token_id = tokenizer.pad_token_id
    projector_state = (
        load_tensor_state(args.projector_checkpoint)
        if args.projector_checkpoint
        else legacy
    )
    if projector_state is None:
        projector = EncoderProjector(codebook.shape[1], base.config.hidden_size).eval()
        init = f"random_projector_seed_{args.seed}"
        print(
            "No projector checkpoint selected: baking a seeded random projector; embeddings need training."
        )
    else:
        projector = load_projector(
            projector_state,
            codebook.shape[1],
            base.config.hidden_size,
            args.projector_prefix,
        )
        init = str(args.projector_checkpoint or args.soulx_checkpoint)
    config = copy.deepcopy(base.config)
    config.tie_word_embeddings = False
    config.soulx_layout = layout
    config.soulx_loss = validate_loss_config(
        json.loads(Path(args.loss_config).read_text()) if args.loss_config else {}
    )
    history_path = getattr(args, "history_config", None)
    config.soulx_history = validate_history_config(
        json.loads(Path(history_path).read_text()) if history_path else {}
    )
    config.architectures = ["SoulXQwen3ForStatePrediction"]
    model = SoulXQwen3ForStatePrediction(config)
    model.model.load_state_dict(base.model.state_dict(), strict=True)
    head = legacy.get("state_head.weight") if legacy is not None else None
    if head is None:
        head = base.get_output_embeddings().weight[layout["state_token_ids"]]
    with torch.no_grad():
        model.state_head.weight.copy_(head)
    del base
    model.to(dtype=getattr(torch, args.dtype))
    error = bake_embeddings(
        model,
        codebook,
        projector.to(args.device),
        layout["audio_token_ids"],
        args.projection_batch_size,
    )
    config.soulx_export = {
        "audio_vocabulary": {
            "tokenizer_source": str(override or args.model),
            "rows_before": base_rows,
            "legacy_rows": legacy_rows,
            "rows_after": model.get_input_embeddings().num_embeddings,
            "prefix": prefix,
            "families_before": audio_id_ranges(families),
            "backbone_families": audio_id_ranges(backbone_families),
            "reused_tokens": len(families[prefix]),
            "added_tokens": size - len(families[prefix]),
            "id_range_after": [min(ids), max(ids)],
        },
        "projector_initialization": init,
        "seed": args.seed,
        "backbone_source": str(args.model),
        "soulx_checkpoint": args.soulx_checkpoint,
        "codebook_source": str(args.glm_tokenizer),
        "codebook_key": codebook_key,
        "codebook_sha256": tensor_digest(codebook),
        "projector_sha256": {
            k: tensor_digest(v) for k, v in projector.state_dict().items()
        },
        "max_embedding_cast_error": error,
    }
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    (output / "soulx_export.json").write_text(
        json.dumps(config.soulx_export, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "vocab_size": config.vocab_size,
                "codebook_size": codebook.shape[0],
                "audio_vocabulary": config.soulx_export["audio_vocabulary"],
                "max_embedding_cast_error": error,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="pretrained_models/Qwen3-0.6B",
        help="Local dense Qwen3 backbone (default: %(default)s)",
    )
    parser.add_argument(
        "--glm-tokenizer",
        default="pretrained_models/glm-4-voice-tokenizer",
        help="Local GLM tokenizer directory or codebook tensor checkpoint (default: %(default)s)",
    )
    parser.add_argument(
        "--codebook-key", help="Override automatic HF/legacy codebook key detection"
    )
    parser.add_argument(
        "--tokenizer", help="Input tokenizer directory; defaults to --model"
    )
    parser.add_argument("--audio-prefix", choices=["glm_audio", "audio"])
    parser.add_argument(
        "--allow-new-audio-family",
        action="store_true",
        help="Explicitly allow adding a second audio token family or remapping existing backbone audio IDs",
    )
    parser.add_argument(
        "--legacy-tokenizer",
        help="Authoritative tokenizer saved with the original checkpoint",
    )
    parser.add_argument(
        "--projector-checkpoint",
        help="Optional trained projector / Lightning state dict",
    )
    parser.add_argument("--projector-prefix", default="audio_projector.")
    parser.add_argument(
        "--soulx-checkpoint",
        help="Optional legacy checkpoint: restore backbone, state head and projector",
    )
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=64,
        help="Original LoRA alpha when merging (default 64)",
    )
    parser.add_argument(
        "--loss-config", help="Optional JSON loss settings saved with the model"
    )
    parser.add_argument(
        "--history-config",
        help="Optional JSON BC history perturbation settings saved with the model",
    )
    parser.add_argument(
        "--output",
        default="pretrained_models/Qwen3-0.6B-woasr-native",
        help="Prepared checkpoint directory (default: %(default)s)",
    )
    parser.add_argument(
        "--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16"
    )
    parser.add_argument(
        "--device", default="cpu", help="Device for one-time projector computation"
    )
    parser.add_argument("--projection-batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
