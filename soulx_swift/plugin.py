"""ms-swift 4.3 external plugin. Load via --external_plugins."""

import json
import os
import sys
from pathlib import Path

import torch

# Swift imports an external plugin by file path, including on each DDP worker.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swift.loss import BaseLoss, loss_map
from swift.model import ModelLoader, ModelMeta, register_model
from swift.template import Template, TemplateMeta, register_template

from soulx_swift.data import (
    DEFAULT_HISTORY,
    encode_sequence,
    full_vocab_labels,
    history_config_from_env,
    lm_layout,
)
from soulx_swift.intent_labels import apply_intent_labels
from soulx_swift.loss import intent_loss, state_loss, validate_loss_config
from soulx_swift.model import SoulXQwen3ForStatePrediction


class SoulXLoader(ModelLoader):
    default_trust_remote_code = False

    def get_config(self, model_dir):
        cfg = super().get_config(model_dir)
        if (
            os.getenv("WOASR_BACKEND") == "glm_intent"
            and getattr(cfg, "soulx_intent", None) is None
        ):
            raise ValueError(
                "Run python -m soulx_swift.prepare_intent before glm_intent training"
            )
        cfg.soulx_history = history_config_from_env(getattr(cfg, "soulx_history", None))
        return cfg

    def get_model(self, model_dir, config, processor, model_kwargs):
        self.auto_model_cls = SoulXQwen3ForStatePrediction
        loss_path = os.environ.get("SOULX_LOSS_CONFIG")
        if loss_path:
            config.soulx_loss = validate_loss_config(
                json.loads(Path(loss_path).read_text())
            )
        else:
            config.soulx_loss = validate_loss_config(getattr(config, "soulx_loss", {}))
        config.soulx_history = history_config_from_env(
            getattr(config, "soulx_history", None)
        )
        config.use_cache = False
        return super().get_model(model_dir, config, processor, model_kwargs)


class DuplexLMLoader(ModelLoader):
    def get_config(self, model_dir):
        from transformers import AutoTokenizer

        cfg = super().get_config(model_dir)
        history_cfg = history_config_from_env(getattr(cfg, "soulx_history", None))
        if history_cfg != DEFAULT_HISTORY:
            raise ValueError(
                "History perturbation requires WOASR_BACKEND=glm (soulx_qwen3)"
            )
        cfg.soulx_layout = lm_layout(AutoTokenizer.from_pretrained(model_dir), cfg)
        cfg.soulx_objective = "duplex_pure_ce"
        return cfg


class SoulXTemplate(Template):
    support_padding_free = False
    model_accepts_loss_kwargs = True

    def _encode(self, inputs):
        if self.sequence_parallel_size != 1:
            raise ValueError(
                "Use DDP/DeepSpeed data parallelism; sequence parallelism is not supported"
            )
        if len(inputs.messages) != 1 or inputs.messages[0]["role"] != "assistant":
            raise ValueError(
                "Expected one assistant message containing the woASR sequence"
            )
        history_cfg = history_config_from_env(
            getattr(self.config, "soulx_history", None)
        )
        with_intent = getattr(self.config, "soulx_intent", None) is not None
        if with_intent and history_cfg != DEFAULT_HISTORY:
            raise ValueError("Four-state + intent requires unmodified BC source labels")
        # No ChatML, thinking prefix, text labels or EOS is inserted.
        encoded = encode_sequence(
            inputs.messages[0]["content"],
            self.config.soulx_layout,
            bc_boundary_extend=history_cfg["bc_boundary_extend"],
        )
        if self.max_length is not None and len(encoded["input_ids"]) > self.max_length:
            raise ValueError(
                "Sample exceeds max_length; split it upstream or explicitly truncate during conversion"
            )
        if all(y == -100 for y in encoded["labels"]):
            raise ValueError("Sample has no trusted state targets")
        if getattr(self.config, "soulx_objective", None) == "duplex_pure_ce":
            encoded["labels"] = full_vocab_labels(encoded, self.config.soulx_layout)
        elif with_intent:
            encoded["intent_version"] = self.config.soulx_intent["version"]
            apply_intent_labels(
                encoded, self.config.soulx_layout, version=encoded["intent_version"]
            )
        return encoded

    def _data_collator(self, batch, *, padding_to=None):
        result = super()._data_collator(batch, padding_to=padding_to)
        if getattr(self.config, "soulx_intent", None) is not None:
            if any(
                "intent_targets" not in row
                or row.get("intent_version", 1) != self.config.soulx_intent["version"]
                for row in batch
            ):
                raise ValueError(
                    "Missing or outdated intent targets. Rebuild cached encodings"
                )
            # Follow Swift's actual padding, including validation with left padding.
            targets = torch.full_like(result["labels"], -100)
            targets[result["attention_mask"].bool()] = torch.cat(
                [
                    torch.as_tensor(row["intent_targets"], dtype=torch.long)
                    for row in batch
                ]
            )
            result["intent_targets"] = targets
        return result


class SoulXStateLoss(BaseLoss):
    def __call__(
        self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs
    ):
        if loss_scale is not None:
            raise ValueError(
                "Use soulx_loss.class_weights; per-message loss_scale is unsupported"
            )
        model = self.trainer.accelerator.unwrap_model(self.trainer.model)
        if getattr(model.config, "soulx_intent", None) is not None:
            return intent_loss(
                outputs.logits,
                labels,
                outputs.get("intent_logits"),
                outputs.get("intent_targets"),
                model.config.soulx_intent,
                num_items_in_batch,
                metrics=None if model.training else self.trainer.custom_metrics["eval"],
            )
        return state_loss(
            outputs.logits, labels, model.config.soulx_loss, num_items_in_batch
        )


register_template(
    TemplateMeta(
        "soulx_woasr",
        prefix=[],
        prompt=["{{QUERY}}"],
        chat_sep=None,
        suffix=[],
        template_cls=SoulXTemplate,
    )
)
register_model(
    ModelMeta(
        "soulx_qwen3",
        [],
        loader=SoulXLoader,
        template="soulx_woasr",
        architectures=["SoulXQwen3ForStatePrediction"],
        additional_saved_files=["soulx_export.json"],
    )
)
loss_map["soulx_state"] = SoulXStateLoss

register_model(
    ModelMeta("soulx_duplex_lm", [], loader=DuplexLMLoader, template="soulx_woasr")
)
