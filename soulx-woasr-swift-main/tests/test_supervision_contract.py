import json

import pytest
import torch
from test_swift_woasr import sequence, tiny_config

from soulx_swift.audit_data import audit
from soulx_swift.convert_data import convert
from soulx_swift.data import (
    STATE_TOKENS,
    UNKNOWN_STATE,
    encode_sequence,
    history_config_from_env,
    perturb_bc_history,
    validate_history_config,
)
from soulx_swift.evaluate import event_offsets
from soulx_swift.loss import state_loss
from soulx_swift.model import SoulXQwen3ForStatePrediction


def masked_sequence():
    return sequence((0, 1, 2)).replace(STATE_TOKENS[1], UNKNOWN_STATE)


def test_uncertain_state_is_not_a_target_or_rejected_history():
    layout = tiny_config().soulx_layout
    row = encode_sequence(masked_sequence(), layout, block_loss_mask=[1, 0, 1])
    assert row["labels"][4::3] == [0, -100, 2]
    assert row["input_ids"][7] == layout["unknown_state_token_id"]
    assert len(row["input_ids"]) == 11
    with pytest.raises(ValueError, match="rejected labels"):
        encode_sequence(sequence(), layout, block_loss_mask=[1, 0, 1])
    with pytest.raises(ValueError, match="rejected labels"):
        encode_sequence(masked_sequence(), layout, block_loss_mask=[1, 1, 1])
    with pytest.raises(ValueError, match="one 0/1"):
        encode_sequence(masked_sequence(), layout, block_loss_mask=[1, 0])
    logits = torch.randn(1, 11, 5, requires_grad=True)
    labels = torch.tensor([row["labels"]])
    expected = torch.nn.functional.cross_entropy(
        logits[0, [3, 9]], torch.tensor([0, 2])
    )
    torch.testing.assert_close(state_loss(logits, labels), expected)
    grad = torch.autograd.grad(state_loss(logits, labels), logits)[0]
    assert grad[0, 6].abs().sum() == 0
    # Unknown middle block does not create an artificial adjacent transition.
    torch.testing.assert_close(
        state_loss(logits, labels, {"transition_weight": 3}), expected
    )


def test_conversion_is_atomic_preserves_groups_and_rejects_silent_truncation(tmp_path):
    src, dst = tmp_path / "input.jsonl", tmp_path / "out.jsonl"
    layout = tiny_config().soulx_layout
    row = {
        "sequence": masked_sequence(),
        "block_loss_mask": [1, 0, 1],
        "recording_id": "a",
        "id": "a-1",
    }
    src.write_text(json.dumps(row) + "\n" + json.dumps({"sequence": "bad"}) + "\n")
    with pytest.raises(ValueError):
        convert(src, dst, layout)
    assert not dst.exists()
    assert not list(tmp_path.glob(".soulx-convert-*"))
    src.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="exceeds max_length"):
        convert(src, dst, layout, 5)
    result = convert(src, dst, layout)
    saved = json.loads(dst.read_text())
    assert result["masked_blocks"] == 1 and saved["recording_id"] == "a"
    assert saved["block_loss_mask"] == [1, 0, 1]
    assert saved["messages"][0]["content"] == masked_sequence()
    with pytest.raises(FileExistsError):
        convert(src, dst, layout)
    shorter = tmp_path / "short.jsonl"
    assert convert(src, shorter, layout, 5, True)["truncated_samples"] == 1
    assert (
        len(
            encode_sequence(
                json.loads(shorter.read_text())["messages"][0]["content"], layout
            )["input_ids"]
        )
        == 5
    )


def test_audit_detects_recording_leakage_even_for_different_clips(tmp_path):
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text(
        json.dumps({"sequence": sequence(), "id": "clip1", "recording_id": "same"})
        + "\n"
    )
    val.write_text(
        json.dumps({"sequence": sequence(), "id": "clip2", "recording_id": "same"})
        + "\n"
    )
    result = audit(train, val, tiny_config().soulx_layout, "recording_id")
    assert result["leakage_detected"] and result["overlapping_groups"] == ["same"]
    assert not result["overlapping_identity_keys"]
    with pytest.raises(ValueError, match="missing string group"):
        audit(train, val, tiny_config().soulx_layout, "conversation_id")


def test_event_scoring_never_bridges_masked_time():
    # A reference before the gap and a prediction after it must not match.
    assert event_offsets([0, 2, -100, 0, 0], [0, 0, 0, 0, 2], 2, 4) == (1, 1, [])
    # The first known block after a gap has an unknown predecessor: no onset label.
    assert event_offsets([0, -100, 2], [0, 0, 2], 2, 2) == (0, 0, [])
    assert event_offsets([0, 2, 0], [0, 0, 2], 2, 2) == (1, 1, [1])


def test_history_config_validation_and_env_overrides(tmp_path):
    assert validate_history_config() == {
        "bc_prefix_nonidle_prob": 0.0,
        "bc_prefix_max_blocks": 0,
        "bc_boundary_extend": False,
    }
    for bad in (
        {"unknown": 1},
        {"bc_prefix_nonidle_prob": True},
        {"bc_prefix_nonidle_prob": -0.1},
        {"bc_prefix_nonidle_prob": 1.1},
        {"bc_prefix_max_blocks": -1},
        {"bc_prefix_max_blocks": True},
        {"bc_boundary_extend": 1},
    ):
        with pytest.raises(ValueError):
            validate_history_config(bad)
    cfg_file = tmp_path / "history.json"
    cfg_file.write_text(
        json.dumps(
            {
                "bc_prefix_nonidle_prob": 0.4,
                "bc_prefix_max_blocks": 2,
                "bc_boundary_extend": False,
            }
        )
    )
    resolved = history_config_from_env(
        {"bc_prefix_nonidle_prob": 0.1},
        env={
            "SOULX_HISTORY_CONFIG": str(cfg_file),
            "BC_PREFIX_NONIDLE_PROB": "0.65",
            "BC_BOUNDARY_EXTEND": "true",
        },
    )
    assert resolved == {
        "bc_prefix_nonidle_prob": 0.65,
        "bc_prefix_max_blocks": 2,
        "bc_boundary_extend": True,
    }


def test_bc_boundary_extend_protects_bc_prefix_and_adjacent_spans():
    layout = tiny_config().soulx_layout
    # Standalone 1-block BC followed by >=2 IDLE blocks extends into the first pause block.
    standalone = encode_sequence(
        sequence((0, 4, 0, 0)), layout, bc_boundary_extend=True
    )
    assert standalone["labels"][4::3] == [0, 4, 4, 0]
    assert standalone["input_ids"][4::3] == [
        layout["state_token_ids"][s] for s in (0, 4, 4, 0)
    ]
    # Standalone BC followed by 1 IDLE block at EOF also extends cleanly.
    at_eof = encode_sequence(sequence((4, 0)), layout, bc_boundary_extend=True)
    assert at_eof["labels"][4::3] == [4, 4]
    # bc_prefix (`BC -> nonidle -> complete -> idle`) must never be altered.
    bc_prefix = encode_sequence(
        sequence((4, 4, 1, 2, 0)), layout, bc_boundary_extend=True
    )
    assert bc_prefix["labels"][4::3] == [4, 4, 1, 2, 0]
    # Two separate BCs separated by a single IDLE block must not merge into one run.
    two_bcs = encode_sequence(sequence((4, 0, 4, 0)), layout, bc_boundary_extend=True)
    assert two_bcs["labels"][4::3] == [4, 0, 4, 4]
    # Single IDLE block immediately before ordinary speech must remain IDLE.
    before_speech = encode_sequence(
        sequence((4, 0, 1, 2)), layout, bc_boundary_extend=True
    )
    assert before_speech["labels"][4::3] == [4, 0, 1, 2]


def test_perturb_bc_history_recovers_without_creating_nonidle_to_idle(tmp_path):
    cfg = tiny_config()
    layout = cfg.soulx_layout
    state_ids = layout["state_token_ids"]
    nonidle_id, bc_id = state_ids[1], state_ids[4]

    # Row 0: standalone 3-block BC [0, 4, 4, 4, 0] -> strict prefix (1 or 2 blocks) perturbed.
    # Row 1: bc_prefix [4, 4, 1, 2, 0] -> must remain completely untouched.
    row0 = encode_sequence(sequence((0, 4, 4, 4, 0)), layout)
    row1 = encode_sequence(sequence((4, 4, 1, 2, 0)), layout)
    # Test left-padding invariance by prepending 2 pad tokens.
    batch = torch.tensor(
        [
            [0, 0, *row0["input_ids"]],
            [0, 0, *row1["input_ids"]],
        ]
    )
    original = batch.clone()
    gen = torch.Generator().manual_seed(123)
    seen_prefixes = set()
    for _ in range(30):
        out = perturb_bc_history(
            batch,
            layout,
            {"bc_prefix_nonidle_prob": 1.0, "bc_prefix_max_blocks": 0},
            generator=gen,
        )
        assert torch.equal(batch, original), "must not mutate input_ids in place"
        assert torch.equal(out[1], original[1]), "bc_prefix span must not be perturbed"
        bc_slots = out[0, [2 + 4 + 3 * k for k in (1, 2, 3)]].tolist()
        # Final BC block MUST stay bc_id so `nonidle -> idle` never occurs.
        assert bc_slots[-1] == bc_id
        prefix_nonidle = sum(tok == nonidle_id for tok in bc_slots)
        assert prefix_nonidle in (1, 2)
        seen_prefixes.add(prefix_nonidle)
    assert seen_prefixes == {1, 2}

    # Cap max_blocks=1 forces exactly 1 leading block to become nonidle.
    capped = perturb_bc_history(
        batch,
        layout,
        {"bc_prefix_nonidle_prob": 1.0, "bc_prefix_max_blocks": 1},
        generator=gen,
    )
    assert capped[0, [2 + 4 + 3 * k for k in (1, 2, 3)]].tolist() == [
        nonidle_id,
        bc_id,
        bc_id,
    ]

    # Model integration: train() perturbs even when labels=None (as in Swift custom BaseLoss),
    # leaves first BC block's own logit unchanged, updates subsequent logits, and eval() never perturbs.
    cfg.soulx_history = {
        "bc_prefix_nonidle_prob": 1.0,
        "bc_prefix_max_blocks": 1,
        "bc_boundary_extend": True,
    }
    model = SoulXQwen3ForStatePrediction(cfg)
    enc = encode_sequence(sequence((4, 0, 0)), layout, bc_boundary_extend=True)
    assert enc["labels"][4::3] == [4, 4, 0]
    x = torch.tensor([enc["input_ids"]])
    y = torch.tensor([enc["labels"]])
    expected_perturbed = x.clone()
    expected_perturbed[0, 4] = nonidle_id

    model.eval()
    with torch.no_grad():
        eval_logits = model(input_ids=x).logits
        manual_perturbed_logits = model(input_ids=expected_perturbed).logits

    model.train()
    # Pass labels=None to mirror ms-swift Trainer popping labels before model(**inputs).
    train_out = model(input_ids=x)
    # Block 0 prediction (pos 3) precedes state slot 4 -> identical to unperturbed eval.
    torch.testing.assert_close(train_out.logits[:, :4], eval_logits[:, :4])
    # Block 1 prediction (pos 6) sees perturbed `<|user_nonidle|>` history at slot 4.
    torch.testing.assert_close(train_out.logits, manual_perturbed_logits)
    loss = state_loss(train_out.logits, y)
    loss.backward()
    assert model.state_head.weight.grad.abs().sum() > 0

    model.save_pretrained(tmp_path / "ckpt")
    reloaded = SoulXQwen3ForStatePrediction.from_pretrained(tmp_path / "ckpt")
    assert reloaded.config.soulx_history == cfg.soulx_history
