"""Additive state losses, normalized by target count across an optimizer step."""

import math

import torch
from torch.nn import functional as F

DEFAULT_LOSS = {
    "class_weights": [1.0, 1.0, 1.0, 1.0, 1.0],
    "focal_gamma": 0.0,
    "confusion_scale": 0.0,
    "confusion_cost": [[0.0] * 5 for _ in range(5)],
    "transition_weight": 1.0,
}


def validate_loss_config(config):
    unknown = set(config) - set(DEFAULT_LOSS)
    if unknown:
        raise ValueError(f"Unknown loss options: {sorted(unknown)}")
    result = {**DEFAULT_LOSS, **config}
    weights = result["class_weights"]
    costs = result["confusion_cost"]
    if len(weights) != 5 or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("class_weights must contain five finite positive values")
    if len(costs) != 5 or any(len(row) != 5 for row in costs):
        raise ValueError(
            "confusion_cost must be a 5x5 matrix, true state by predicted state"
        )
    if any(not math.isfinite(v) or v < 0 for row in costs for v in row):
        raise ValueError("confusion costs must be finite and nonnegative")
    if any(costs[i][i] != 0 for i in range(5)):
        raise ValueError("confusion_cost diagonal must be zero")
    for key in ("focal_gamma", "confusion_scale", "transition_weight"):
        if not math.isfinite(result[key]) or result[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if result["transition_weight"] < 1:
        raise ValueError(
            "transition_weight must be >= 1 (1 disables boundary emphasis)"
        )
    return result


def validate_intent_config(config):
    if (
        not isinstance(config, dict)
        or set(config) != {"version", "loss_weight"}
        or type(config["version"]) is not int
        or config["version"] not in (1, 2)
    ):
        raise ValueError("Expected soulx_intent version 1 or 2 with loss_weight")
    weight = config["loss_weight"]
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (float, int))
        or not math.isfinite(weight)
        or weight <= 0
    ):
        raise ValueError("Intent loss_weight must be finite and positive")
    return config


def intent_loss(
    logits,
    labels,
    intent_logits,
    intent_targets,
    config,
    num_items_in_batch=None,
    *,
    metrics=None,
):
    """Four-way CE and masked BCE. Both sums share Swift's global state count."""
    weight = validate_intent_config(config)["loss_weight"]
    if (
        logits.ndim != 3
        or logits.shape[-1] != 4
        or logits.shape[:2] != labels.shape
        or intent_targets is None
        or intent_logits is None
        or intent_targets.shape != labels.shape
        or intent_logits.shape != labels.shape
    ):
        raise ValueError(
            "Expected four state logits, aligned intent logits and intent_targets"
        )
    # Each prediction comes from the second audio code, never the target token.
    states = labels[:, 1:]
    targets = intent_targets[:, 1:]
    valid = states != -100
    supervised = targets != -100
    if (supervised & (~valid | ((targets != 0) & (targets != 1)))).any():
        raise ValueError("Intent targets must be 0/1 on trusted state slots or -100")
    ce = F.cross_entropy(logits[:, :-1][valid].float(), states[valid], reduction="none")
    intent_scores = intent_logits[:, :-1][supervised].float()
    intent_gold = targets[supervised]
    bce = F.binary_cross_entropy_with_logits(
        intent_scores,
        intent_gold.float(),
        reduction="none",
    )
    if metrics is not None:
        # Swift's distributed MeanMetric accepts individual observations.
        # Report each task on its own support, independently of the loss weight.
        metrics["state_ce"].update(ce.detach())
        metrics["intent_bce"].update(bce.detach())
        metrics["intent_coverage"].update(supervised[valid].float())
        metrics["intent_positive_fraction"].update(intent_gold.float())
    count = valid.sum() if num_items_in_batch is None else num_items_in_batch
    # Even an empty BCE sum keeps this rank's intent head in the autograd graph.
    return (ce.sum() + weight * bce.sum()) / torch.as_tensor(
        count, device=ce.device
    ).clamp_min(1)


def state_loss(logits, labels, config=None, num_items_in_batch=None):
    """Mean(weight[y] * focal * CE + cost), optionally emphasizing boundaries.

    The denominator is the number of state targets, NOT the sum of batch-local
    weights. This makes the numerator additive across ranks and microbatches.
    ms-swift supplies the accumulated global count and applies the DDP factor.
    Transition emphasis uses the ground-truth preceding state in this sample;
    it never smooths predictions or joins separate conversations.
    """
    cfg = validate_loss_config(config or {})
    if logits.ndim != 3 or logits.shape[-1] != 5 or logits.shape[:2] != labels.shape:
        raise ValueError("Expected logits [B,T,5] and unshifted labels [B,T]")
    shifted = labels[:, 1:]
    valid = shifted != -100
    targets = shifted[valid]
    if ((targets < 0) | (targets >= 5)).any():
        raise ValueError("State labels must be classes 0..4, not native token IDs")
    selected = logits[:, :-1][valid].float()
    if not targets.numel():
        return logits.sum() * 0.0
    # Recommended path: exactly ordinary CE, with only untrusted slots ignored.
    if (
        cfg["class_weights"] == [1.0] * 5
        and cfg["focal_gamma"] == 0
        and cfg["confusion_scale"] == 0
        and cfg["transition_weight"] == 1
    ):
        count = targets.numel() if num_items_in_batch is None else num_items_in_batch
        return F.cross_entropy(selected, targets, reduction="sum") / torch.as_tensor(
            count, device=selected.device
        ).clamp_min(1)
    ce = F.cross_entropy(selected, targets, reduction="none")
    weights = selected.new_tensor(cfg["class_weights"])[targets]
    terms = weights * (1.0 - torch.exp(-ce)).pow(cfg["focal_gamma"]) * ce
    if cfg["confusion_scale"]:
        cost = selected.new_tensor(cfg["confusion_cost"])[targets]
        terms = terms + cfg["confusion_scale"] * (selected.softmax(-1) * cost).sum(-1)
    if cfg["transition_weight"] != 1:
        boundary = torch.zeros_like(valid)
        if valid.shape[1] > 3:
            # Fixed grammar: adjacent supervised states are three positions apart.
            boundary[:, 3:] = (
                valid[:, 3:]
                & valid[:, :-3]
                & ~valid[:, 1:-2]
                & ~valid[:, 2:-1]
                & (shifted[:, 3:] != shifted[:, :-3])
            )
        terms = terms * torch.where(boundary[valid], cfg["transition_weight"], 1.0)
    count = targets.numel() if num_items_in_batch is None else num_items_in_batch
    return terms.sum() / torch.as_tensor(count, device=terms.device).clamp_min(1)
