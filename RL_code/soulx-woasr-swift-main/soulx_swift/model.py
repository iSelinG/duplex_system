"""Qwen3 body + the existing five-state head; no runtime audio projector."""

from copy import deepcopy
from typing import ClassVar

import torch
from torch import nn
from transformers import GenerationConfig, Qwen3Model, Qwen3PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .data import perturb_bc_history
from .loss import state_loss
from .turns import DEFAULT_IDLE_THRESHOLD, next_states


class SoulXQwen3ForStatePrediction(Qwen3PreTrainedModel):
    _tied_weights_keys: ClassVar[dict[str, str]] = {}

    def __init__(self, config):
        super().__init__(config)
        if not hasattr(config, "soulx_layout"):
            raise ValueError("Prepare the native embedding checkpoint before training")
        config.tie_word_embeddings = False
        self.model = Qwen3Model(config)
        self.state_head = nn.Linear(config.hidden_size, 5, bias=False)
        self.post_init()
        # Swift prepares generation settings even for a custom non-generative head.
        self.generation_config = GenerationConfig.from_model_config(config)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        return_dict=True,
        num_items_in_batch=None,
        **kwargs,
    ):
        if self.training and input_ids is not None:
            history_cfg = getattr(self.config, "soulx_history", None)
            if history_cfg:
                input_ids = perturb_bc_history(
                    input_ids, self.config.soulx_layout, history_cfg
                )
        # All audio and previous-state IDs use the same native embedding lookup.
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        logits = self.state_head(output.last_hidden_state)
        loss = (
            None
            if labels is None
            else state_loss(
                logits,
                labels,
                getattr(self.config, "soulx_loss", {}),
                num_items_in_batch,
            )
        )
        result = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=output.past_key_values,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )
        return result if return_dict else result.to_tuple()

    next_states = staticmethod(next_states)

    @torch.no_grad()
    def closed_loop_decode(
        self,
        input_ids,
        complete_bias=0.0,
        nonidle_min_complete_prob=0.0,
        *,
        finalize_mode="raw",
    ):
        """One unpadded conversation; feed predicted native state IDs back in."""
        if self.training:
            raise ValueError("Call model.eval() before closed-loop decoding")
        if (
            input_ids.ndim != 2
            or input_ids.shape[0] != 1
            or input_ids.shape[1] < 5
            or (input_ids.shape[1] - 2) % 3
        ):
            raise ValueError(
                "Expected one unpadded header + audio/audio/state sequence"
            )
        decoder = NativeBlockDecoder(
            self,
            complete_bias,
            nonidle_min_complete_prob=nonidle_min_complete_prob,
            finalize_mode=finalize_mode,
        )
        decoder.start_segment(input_ids[:, :2])
        states, logits = [], []
        for pos in range(2, input_ids.shape[1], 3):
            state, raw = decoder.push(input_ids[:, pos : pos + 2])
            states.append(state)
            logits.append(raw)
        return torch.stack(states, dim=1), torch.stack(logits, dim=1)


class NativeBlockDecoder:
    """Incremental GLM backend. Each input is two native audio embedding IDs."""

    def __init__(
        self,
        model,
        complete_bias=0.0,
        *,
        nonidle_min_complete_prob=0.0,
        raw_complete_threshold=None,
        finalize_mode="raw",
        idle_threshold=DEFAULT_IDLE_THRESHOLD,
        minimal_fsm=False,
        allowed_next=None,
        force_first_nonidle=False,
    ):
        if model.training:
            raise ValueError("Call model.eval() before closed-loop decoding")
        self.model = model
        self.raw_complete_threshold = raw_complete_threshold
        self.finalize_mode = finalize_mode
        self.idle_threshold = idle_threshold
        if minimal_fsm and allowed_next is not None:
            raise ValueError(
                "Choose either minimal_fsm or an explicit transition table"
            )
        self.allowed_next = allowed_next
        self.minimal_fsm = minimal_fsm
        self.force_first_nonidle = force_first_nonidle
        self.complete_bias = complete_bias
        self.nonidle_min_complete_prob = nonidle_min_complete_prob
        layout = model.config.soulx_layout
        device = model.get_input_embeddings().weight.device
        self.header = torch.tensor([layout["header_token_ids"]], device=device)
        self.state_ids = torch.tensor(layout["state_token_ids"], device=device)
        self.start_segment()

    def start_segment(self, header=None):
        self.history = self.header if header is None else header
        self.previous = self.history.new_full((1,), -1)
        self.cache = None

    def feedback_checkpoint(self):
        """KV ends after both candidate audio IDs. Its predicted state is still queued."""
        length = self.cache.get_seq_length()
        # A sliding cache can evict the prefix while the decision is pending.
        snapshot = deepcopy(self.cache) if any(self.cache.is_sliding) else None
        return length, snapshot

    def restore_feedback(self, checkpoint, state_id):
        length, snapshot = checkpoint
        if snapshot is None:
            self.cache.crop(length)
        else:
            self.cache = snapshot
        self.previous = self.previous.new_full((1,), state_id)
        self.history = self.state_ids[self.previous, None]

    @torch.no_grad()
    def push(self, audio_ids, *, speaking=False):
        if audio_ids.shape != (1, 2):
            raise ValueError("Expected two native audio token IDs with shape [1, 2]")
        out = self.model(
            input_ids=torch.cat((self.history, audio_ids), dim=1),
            past_key_values=self.cache,
            use_cache=True,
        )
        raw = out.logits[:, -1]
        self.previous = next_states(
            raw,
            self.previous,
            self.complete_bias,
            self.nonidle_min_complete_prob,
            speaking=speaking,
            raw_complete_threshold=self.raw_complete_threshold,
            finalize_mode=self.finalize_mode,
            idle_threshold=self.idle_threshold,
            minimal_fsm=self.minimal_fsm,
            allowed_next=self.allowed_next,
            force_first_nonidle=self.force_first_nonidle,
        )
        self.cache = out.past_key_values
        self.history = self.state_ids[self.previous, None]
        return self.previous, raw
