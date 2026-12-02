"""Qwen3 body + the existing five-state head; no runtime audio projector."""

from copy import deepcopy
from typing import ClassVar

import torch
from torch import nn
from transformers import GenerationConfig, Qwen3Model, Qwen3PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .loss import state_loss
from runtime.policy.config import legacy_policy, validate_policy
from runtime.policy.core import decide_block, next_states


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
        self, input_ids, complete_bias=0.0, nonidle_min_complete_prob=0.0, policy=None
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
            policy=policy,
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
        minimal_fsm=False,
        allowed_next=None,
        policy=None,
    ):
        if model.training:
            raise ValueError("Call model.eval() before closed-loop decoding")
        self.model = model
        if minimal_fsm and allowed_next is not None:
            raise ValueError(
                "Choose either minimal_fsm or an explicit transition table"
            )
        if policy is None:
            self.policy = legacy_policy(
                complete_bias,
                nonidle_min_complete_prob,
                raw_complete_threshold,
                minimal_fsm,
            )
            self.minimal_override = None
            self.raw_override = None
        else:
            self.policy = validate_policy(deepcopy(policy))
            if complete_bias:
                self.policy["runtime"]["score"]["complete_bias"]["value"] = float(complete_bias)
            if nonidle_min_complete_prob > 0:
                self.policy["runtime"]["score"]["conditional_bias_gate"]["enabled"] = True
                self.policy["runtime"]["score"]["conditional_bias_gate"][
                    "min_raw_complete_prob"
                ] = float(nonidle_min_complete_prob)
            self.minimal_override = True if minimal_fsm else None
            self.raw_override = raw_complete_threshold
        self.allowed_next = allowed_next
        layout = model.config.soulx_layout
        device = model.get_input_embeddings().weight.device
        self.header = torch.tensor([layout["header_token_ids"]], device=device)
        self.state_ids = torch.tensor(layout["state_token_ids"], device=device)
        self.mistake_len = torch.zeros(1, dtype=torch.long, device=device)
        self._last_decision = None
        self.start_segment()

    def start_segment(self, header=None):
        self.history = self.header if header is None else header
        self.previous = self.history.new_full((1,), -1)
        self.cache = None
        self.mistake_len = torch.zeros(1, dtype=torch.long, device=self.state_ids.device)
        self._last_decision = None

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
    def push(self, audio_ids, *, speaking=False, force_if_state=None, force_to=None):
        if audio_ids.shape != (1, 2):
            raise ValueError("Expected two native audio token IDs with shape [1, 2]")
        out = self.model(
            input_ids=torch.cat((self.history, audio_ids), dim=1),
            past_key_values=self.cache,
            use_cache=True,
        )
        raw = out.logits[:, -1]
        decision = decide_block(
            raw,
            self.previous,
            self.policy["runtime"],
            speaking=speaking,
            mistake_len=self.mistake_len,
            allowed_next_override=self.allowed_next,
            minimal_override=self.minimal_override,
            raw_complete_threshold=self.raw_override,
        )
        state = decision.state
        self.mistake_len = decision.mistake_len
        if force_if_state is not None and force_to is not None:
            forced = state == force_if_state
            state = torch.where(forced, torch.full_like(state, force_to), state)
        self.previous = state
        self._last_decision = decision
        self.cache = out.past_key_values
        self.history = self.state_ids[self.previous, None]
        return self.previous, raw
