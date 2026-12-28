import json
import sys

import pytest
from test_swift_woasr import sequence, tiny_config

from soulx_swift.data import STATE_TOKENS, UNKNOWN_STATE, encode_sequence
from soulx_swift.intent_labels import apply_intent_labels, audit_intent, main

MASK = -100


@pytest.fixture(scope="module")
def layout():
    return tiny_config().soulx_layout


@pytest.mark.parametrize(
    "states, expected",
    [
        ([0, 1, 1, 2, 0], [MASK, MASK, 1, 1, MASK]),
        ([1, 3, 0, 1, 2], [MASK, 1, MASK, MASK, 1]),
        ([4, 4, 0, 0], [MASK, 0, 0, MASK]),
        ([0, 4, 0, 1, 3], [MASK, MASK, 0, MASK, 1]),
        ([4, 0, 4, 0], [MASK, 0, MASK, 0]),
        ([4, 4, 1, 1, 3], [MASK, MASK, MASK, 1, 1]),
        ([2, 3, 1, 2, 2], [MASK, MASK, MASK, 1, MASK]),
        ([1, 1, 4, 4, 0], [MASK] * 5),
        ([1, 4, 1, 2], [MASK] * 4),
        ([4, 4, 3], [MASK] * 3),
        ([1, 1, 0], [MASK] * 3),
        ([1, 1], [MASK] * 2),
        ([4, 4], [MASK] * 2),
    ],
)
def test_weak_intent_matches_only_anchored_runs(layout, states, expected):
    row = encode_sequence(sequence(states), layout)
    ids = row["input_ids"].copy()
    assert apply_intent_labels(row, layout, version=1) is row
    mapped = [1 if s == 4 else s for s in states]
    assert row["labels"][4::3] == mapped
    ids[4::3] = [layout["state_token_ids"][s] for s in mapped]
    assert row["input_ids"] == ids
    assert row["intent_targets"] == [MASK, MASK] + [
        value for target in expected for value in (MASK, MASK, target)
    ]
    with pytest.raises(ValueError, match="already"):
        apply_intent_labels(row, layout)


def test_mask_and_truncation_do_not_leak_future_intent(layout):
    text = sequence([1, 1, 0, 2, 4, 4, 0]).replace(STATE_TOKENS[0], UNKNOWN_STATE)
    row = encode_sequence(text, layout)
    apply_intent_labels(row, layout)
    assert row["intent_targets"][4::3] == [MASK] * 7
    assert row["labels"][4::3] == [1, 1, MASK, 2, 1, 1, MASK]
    assert row["input_ids"][10] == layout["unknown_state_token_id"]
    cut = encode_sequence(sequence([1, 1, 2]), layout, max_length=8)
    apply_intent_labels(cut, layout)
    assert cut["intent_targets"] == [MASK] * 8


def test_pre_glm_audit_matches_tokenized_row(layout, tmp_path):
    path = tmp_path / "targets.jsonl"
    states = [MASK, 4, 4, 0, 1, 1, 3]
    row = {"state_label_ids": states, "block_loss_mask": [0] + [1] * 6}
    path.write_text(json.dumps(row))
    report = audit_intent(path)
    text = sequence([2, *states[1:]]).replace(STATE_TOKENS[2], UNKNOWN_STATE)
    path.write_text(json.dumps({"sequence": text}))
    assert audit_intent(path, layout) == report
    with pytest.raises(ValueError, match="--model"):
        audit_intent(path)
    row["block_loss_mask"][0] = 1
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Mask and state_label_ids"):
        audit_intent(path)


def test_cli_audit_uses_same_conversion_across_formats(
    layout, tmp_path, monkeypatch, capsys
):
    (tmp_path / "config.json").write_text(json.dumps({"soulx_layout": layout}))
    path = tmp_path / "data.jsonl"
    rows = [
        {"text": sequence([4, 4, 0]).replace("<|audio_", "<|glm_audio_")},
        {"sequence": sequence([1, 1, 2])},
        {"messages": [{"role": "assistant", "content": sequence([1, 1])}]},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--model", str(tmp_path), "--input", str(path), "--examples", "1"],
    )
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["samples"] == 3 and result["samples_without_intent"] == 1
    assert result["max_tokens"] == 11 and result["blocks"] == 8
    assert result["intent"] == {"positive": 3, "negative": 3, "masked": 2}
    assert result["runs"] == {"complete": 1, "backchannel": 1, "open_eof": 1}
    assert result["by_source_state"]["idle"]["negative"] == 1
    assert result["examples"] == [
        {"row": 1, "source": [4, 4, 0], "state": [1, 1, 0], "intent": [0, 0, 0]}
    ]
    path.write_text(json.dumps({"text": sequence([1, 2]), "block_loss_mask": [0, 1]}))
    with pytest.raises(ValueError, match="row 1: Masked state inputs"):
        audit_intent(path, layout)


@pytest.mark.parametrize(
    "states, expected",
    [
        ([0, 1, 1, 1, 2, 0, 0], [0, 1, 1, 1, 1, 0, 0]),
        ([1, 2, 1, 2, 0], [1, 1, 1, 1, 0]),
        ([1, 3, 0, 0, 1, 2, 0], [1, 1, 1, 1, 1, 1, 0]),
        ([4, 4, 0, 0, 4, 0], [0] * 6),
        ([4, 4, 1, 1, 3], [MASK, MASK, 1, 1, 1]),
        ([1, 3, 0, 4, 0], [1, 1, 1, 0, 0]),
        ([1, 1, 4, 4, 0], [MASK] * 5),
        ([1, 1], [MASK] * 2),
    ],
)
def test_v2_supervises_first_block_and_holds_through_incomplete(
    layout, states, expected
):
    row = apply_intent_labels(encode_sequence(sequence(states), layout), layout)
    assert row["intent_targets"][4::3] == expected
    assert row["labels"][4::3] == [1 if state == 4 else state for state in states]
