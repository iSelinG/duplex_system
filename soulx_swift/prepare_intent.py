"""Create a four-state + turn-intent initialization from a native five-state model."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer

from .data import STATES
from .intent_labels import INTENT_VERSION
from .loss import validate_intent_config
from .model import SoulXQwen3ForStatePrediction, configure_intent


@torch.no_grad()
def prepare_intent(model_dir, output, loss_weight=1.0):
    model_dir, output = Path(model_dir), Path(output)
    if output.exists():
        raise FileExistsError(output)
    intent = validate_intent_config(
        {"version": INTENT_VERSION, "loss_weight": loss_weight}
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model, report = SoulXQwen3ForStatePrediction.from_pretrained(
        model_dir, dtype="auto", local_files_only=True, output_loading_info=True
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if report.get(key):
            raise ValueError(
                f"Cannot convert an incomplete native checkpoint: {key}={report[key]}"
            )
    cfg = model.config
    if (
        model.intent_head is not None
        or tuple(cfg.soulx_layout["states"]) != STATES
        or model.state_head.out_features != 5
    ):
        raise ValueError(
            "Expected a native five-state checkpoint in canonical state order"
        )
    cfg.soulx_intent = intent
    # The new experiment always starts from plain CE and unmodified histories.
    cfg.soulx_loss = {}
    cfg.soulx_history = {}
    configure_intent(cfg)
    weight = model.state_head.weight
    kwargs = {"device": weight.device, "dtype": weight.dtype}
    model.state_head = nn.Linear(cfg.hidden_size, 4, bias=False, **kwargs)
    model.state_head.weight.copy_(weight[:4])
    model.intent_head = nn.Linear(cfg.hidden_size, 1, **kwargs)
    model.intent_head.weight.zero_()
    model.intent_head.bias.zero_()
    info = {
        "source": str(model_dir),
        "state_order": list(STATES[:4]),
        "intent_init": "zero",
        "embedding_rows": model.get_input_embeddings().num_embeddings,
        **intent,
    }
    cfg.soulx_export = {**getattr(cfg, "soulx_export", {}), "turn_intent": info}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        model.save_pretrained(tmp, safe_serialization=True)
        tokenizer.save_pretrained(tmp)
        (Path(tmp) / "soulx_export.json").write_text(
            json.dumps(cfg.soulx_export, indent=2) + "\n"
        )
        Path(tmp).rename(output)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Prepared GLM five-state checkpoint"
    )
    parser.add_argument("--output", required=True, help="New initialization directory")
    parser.add_argument("--intent-loss-weight", type=float, default=1.0)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_intent(args.model, args.output, args.intent_loss_weight), indent=2
        )
    )


if __name__ == "__main__":
    main()
