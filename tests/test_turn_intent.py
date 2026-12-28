import json

import pytest
import torch
from test_swift_woasr import sequence, tiny_config, tiny_tokenizer
from torch.nn import functional as F
from transformers import AutoTokenizer

from soulx_swift.data import encode_sequence
from soulx_swift.intent_labels import apply_intent_labels
from soulx_swift.loss import intent_loss
from soulx_swift.model import NativeBlockDecoder, SoulXQwen3ForStatePrediction
from soulx_swift.prepare_intent import prepare_intent
from soulx_swift.turns import intent_decision, next_states


def intent_config():
    cfg = tiny_config()
    cfg.soulx_intent = {"version": 2, "loss_weight": 0.5}
    return cfg


def tensor_row(config, states):
    encoded = encode_sequence(sequence(states), config.soulx_layout)
    return {
        k: torch.tensor([v])
        for k, v in apply_intent_labels(
            encoded, config.soulx_layout, version=config.soulx_intent["version"]
        ).items()
    }


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_migration_preserves_every_backbone_row_and_native_id(tmp_path, dtype):
    source, dest = tmp_path / "old", tmp_path / "new"
    model = SoulXQwen3ForStatePrediction(tiny_config()).to(dtype=dtype)
    model.config.soulx_export = {"codebook_sha256": "kept"}
    model.save_pretrained(source)
    tokenizer = tiny_tokenizer()
    tokenizer.save_pretrained(source)
    prepare_intent(source, dest, 0.5)
    trained = SoulXQwen3ForStatePrediction.from_pretrained(dest, dtype="auto")
    assert trained.config.soulx_layout == model.config.soulx_layout
    assert trained.config.soulx_intent == intent_config().soulx_intent
    assert (
        json.loads((dest / "soulx_export.json").read_text())["codebook_sha256"]
        == "kept"
    )
    assert AutoTokenizer.from_pretrained(dest).get_vocab() == tokenizer.get_vocab()
    assert trained.state_head.weight.dtype == dtype
    assert torch.equal(trained.state_head.weight, model.state_head.weight[:4])
    for name, value in model.model.state_dict().items():
        assert torch.equal(trained.model.state_dict()[name], value)
    assert all(p.count_nonzero() == 0 for p in trained.intent_head.parameters())
    with pytest.raises(FileExistsError):
        prepare_intent(source, source)
    with pytest.raises(ValueError, match="five-state"):
        prepare_intent(dest, tmp_path / "twice")


def test_both_objectives_are_causal_and_additive_over_uneven_microbatches():
    cfg = intent_config()
    cfg.soulx_intent["version"] = 1
    data = [tensor_row(cfg, s) for s in [(1, 1, 2, 0), (4, 0, 0, 0), (0, 0, 1, 1)]]
    labels = torch.cat([r["labels"] for r in data])
    targets = torch.cat([r["intent_targets"] for r in data])
    logits = torch.randn(3, 14, 4, requires_grad=True)
    intent = torch.randn(3, 14, requires_grad=True)
    expected_ce = F.cross_entropy(
        logits[:, 3::3].reshape(-1, 4), labels[:, 4::3].flatten()
    )
    expected_bce = F.binary_cross_entropy_with_logits(
        intent[[0, 0, 1], [6, 9, 6]], torch.tensor([1.0, 1.0, 0.0]), reduction="sum"
    )
    loss = intent_loss(logits, labels, intent, targets, cfg.soulx_intent)
    torch.testing.assert_close(loss, expected_ce + 0.5 * expected_bce / 12)
    split = sum(
        intent_loss(logits[s], labels[s], intent[s], targets[s], cfg.soulx_intent, 12)
        for s in (slice(0, 1), slice(1, 3))
    )
    torch.testing.assert_close(loss, split)
    loss.backward()
    assert intent.grad.nonzero().tolist() == [[0, 6], [0, 9], [1, 6]]
    assert torch.count_nonzero(logits.grad[:, 4::3]) == 0
    assert torch.count_nonzero(intent.grad[2]) == 0


def test_both_heads_train_and_no_future_anchor_can_change_a_prefix():
    cfg = intent_config()
    model = SoulXQwen3ForStatePrediction(cfg).train()
    positive = tensor_row(cfg, [1, 1, 1, 3])
    negative = tensor_row(cfg, [4, 4, 4, 0])
    p, q = model(**positive), model(**negative)
    assert p.logits.shape == (1, 14, 4) and p.intent_logits.shape == (1, 14)
    torch.testing.assert_close(p.intent_logits[:, :-1], q.intent_logits[:, :-1])
    torch.testing.assert_close(p.logits[:, :-1], q.logits[:, :-1])
    p.loss.backward()
    assert all(param.grad is not None for param in model.parameters())
    assert model.intent_head.weight.grad.abs().sum() > 0
    assert model.state_head.weight.grad.abs().sum() > 0
    assert model.get_input_embeddings().weight.grad.abs().sum() > 0
    model.zero_grad()
    model(**tensor_row(cfg, [1, 1])).loss.backward()
    assert model.intent_head.weight.grad.count_nonzero() == 0
    with pytest.raises(ValueError, match="intent_targets"):
        model(input_ids=positive["input_ids"], labels=positive["labels"])


def test_v1_gate_does_not_latch_first_intent_or_override_incomplete():
    logits = F.one_hot(torch.tensor([1, 2, 3, 2, 0]), 4).float()
    p = torch.tensor([0.99, 0.2, 0.1, 0.5, 0.93])
    states, suppressed = intent_decision(logits, p, 0.5)
    assert states.tolist() == [1, 0, 3, 2, 0]
    assert suppressed.tolist() == [False, True, False, False, False]
    prev = torch.ones(5, dtype=torch.long)
    assert next_states(logits, prev).tolist() == [1, 2, 3, 2, 0]
    assert next_states(F.pad(logits, (0, 1)), prev)[-1].item() == 3
    with pytest.raises(ValueError, match="four-state"):
        NativeBlockDecoder(
            SoulXQwen3ForStatePrediction(tiny_config()).eval(),
            accept_intent_threshold=0.4,
        )


def test_v2_validation_uses_predicted_floor_and_resets_each_row(tmp_path, monkeypatch):
    from soulx_swift.evaluate import main

    cfg = intent_config()
    model = tmp_path / "model"
    SoulXQwen3ForStatePrediction(cfg).save_pretrained(model)
    original = SoulXQwen3ForStatePrediction.forward
    audio = cfg.soulx_layout["audio_token_ids"]

    def scripted(self, input_ids, **kwargs):
        out = original(self, input_ids=input_ids, **kwargs)
        # Each second audio ID selects one fixed prediction, independent of
        # cached vs teacher-forced inputs. Only the first N acquires the floor.
        for code, (state, score) in enumerate([(1, 3), (2, -4), (1, -4), (2, -4)]):
            select = input_ids == audio[2 * code + 1]
            out.logits[select] = F.one_hot(torch.tensor(state), 4).float()
            out.intent_logits[select] = score
        return out

    monkeypatch.setattr(SoulXQwen3ForStatePrediction, "forward", scripted)
    data, report = tmp_path / "val.jsonl", tmp_path / "report.json"
    # Row 1 ends with an unconsumed high N. Row 2 starts with weak N, C.
    rows = [
        sequence((1, 2, 1, 2, 1)),
        sequence((1, 2)).replace("<|audio_1|>", "<|audio_5|>"),
    ]
    data.write_text("".join(json.dumps({"sequence": s}) + "\n" for s in rows))
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            "--model",
            str(model),
            "--data",
            str(data),
            "--output",
            str(report),
            "--device",
            "cpu",
            "--barge-in-threshold",
            "0.8",
        ],
    )
    main()
    result = json.loads(report.read_text())
    assert result["intent"]["accept_threshold"] == 0.8
    for key in (
        "confusion_true_by_predicted",
        "teacher_forced_confusion_true_by_predicted",
    ):
        assert result[key][2] == [2, 0, 1, 0]


@pytest.mark.parametrize(
    "setting",
    ["bc_boundary_extend", "bc_prefix_nonidle_prob", "focal_gamma", "loss_weight"],
)
def test_fail_closed_on_conflicting_training_config(setting):
    cfg = intent_config()
    if setting.startswith("bc_"):
        cfg.soulx_history = {setting: True if setting == "bc_boundary_extend" else 0.3}
    elif setting == "loss_weight":
        cfg.soulx_intent[setting] = float("nan")
    else:
        cfg.soulx_loss = {setting: 0.5}
    with pytest.raises(ValueError):
        SoulXQwen3ForStatePrediction(cfg)
