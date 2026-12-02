import json

import pytest
import torch
from test_swift_woasr import sequence, tiny_config

from soulx_swift.audit_data import audit
from soulx_swift.convert_data import convert
from soulx_swift.data import STATE_TOKENS, UNKNOWN_STATE, encode_sequence
from soulx_swift.evaluate import event_offsets
from soulx_swift.loss import state_loss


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
