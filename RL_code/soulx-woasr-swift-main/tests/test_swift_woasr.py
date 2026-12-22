import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from soulx_swift.data import (
    HEADER,
    STATE_TOKENS,
    UNKNOWN_STATE,
    encode_sequence,
    make_layout,
)
from soulx_swift.loss import state_loss
from soulx_swift.model import SoulXQwen3ForStatePrediction
from soulx_swift.prepare import (
    EncoderProjector,
    bake_embeddings,
    load_projector,
    prepare,
    restore_backbone,
)


def tiny_tokenizer():
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    tokenizer.add_tokens(list(HEADER + STATE_TOKENS), special_tokens=True)
    tokenizer.add_tokens([f"<|audio_{i}|>" for i in range(8)])
    tokenizer.add_tokens([UNKNOWN_STATE], special_tokens=True)
    return tokenizer


def sequence(states=(0, 1, 2)):
    return "".join(HEADER) + "".join(
        f"<|audio_{2 * i % 8}|><|audio_{(2 * i + 1) % 8}|>{STATE_TOKENS[state]}"
        for i, state in enumerate(states)
    )


def tiny_config():
    tokenizer = tiny_tokenizer()
    cfg = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
    )
    cfg.soulx_layout = make_layout(tokenizer, 8)
    cfg.soulx_loss = {}
    return cfg


def test_grammar_shift_truncation_and_bad_tail():
    layout = tiny_config().soulx_layout
    row = encode_sequence(sequence(), layout, max_length=9)
    assert len(row["input_ids"]) == 8
    assert row["labels"] == [-100, -100, -100, -100, 0, -100, -100, 1]
    assert row["input_ids"][4] == layout["state_token_ids"][0]
    with pytest.raises(ValueError, match="Invalid GLM"):
        encode_sequence(sequence() + "<|audio_8|><|audio_1|><|user_idle|>", layout, 5)
    with pytest.raises(ValueError):
        encode_sequence(sequence() + "<|audio_1|>", layout)
    assert encode_sequence(
        sequence().replace(
            STATE_TOKENS[1], "hello<|end_of_sentence|>" + STATE_TOKENS[1]
        ),
        layout,
    ) == encode_sequence(sequence(), layout)


def test_baked_lookup_matches_projector_and_receives_gradient():
    torch.manual_seed(42)
    config = tiny_config()
    model = SoulXQwen3ForStatePrediction(config)
    codebook = torch.randn(8, 6)
    projector = EncoderProjector(6, 16, 12)
    before = model.get_input_embeddings().weight.detach().clone()
    bake_embeddings(
        model, codebook, projector, config.soulx_layout["audio_token_ids"], 3
    )
    ids = torch.tensor(config.soulx_layout["audio_token_ids"])
    torch.testing.assert_close(model.get_input_embeddings()(ids), projector(codebook))
    assert torch.equal(before[:10], model.get_input_embeddings().weight[:10])
    row = {
        k: torch.tensor([v])
        for k, v in encode_sequence(sequence(), config.soulx_layout).items()
    }
    model(**row).loss.backward()
    assert all(p.requires_grad and p.grad is not None for p in model.parameters())
    assert model.get_input_embeddings().weight.grad[ids].abs().sum() > 0
    assert not any(
        "projector" in name or "codebook" in name
        for name, _ in model.named_parameters()
    )


def test_causal_loss_matches_manual_and_empty_is_finite():
    labels = torch.tensor([[-100, -100, -100, -100, 2, -100, -100, 3]])
    logits = torch.randn(1, 8, 5, requires_grad=True)
    expected = F.cross_entropy(logits[0, [3, 6]], torch.tensor([2, 3]))
    torch.testing.assert_close(state_loss(logits, labels), expected)
    # Target token's own hidden state must not predict itself.
    changed = logits.detach().clone()
    changed[:, [4, 7]] = 100
    torch.testing.assert_close(state_loss(changed, labels), expected)
    empty = state_loss(logits, torch.full_like(labels, -100))
    empty.backward()
    assert empty.item() == 0 and torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"class_weights": [1, 2, 3, 4, 5]},
        {"focal_gamma": 1.5},
        {"transition_weight": 2.0},
        {
            "confusion_scale": 0.2,
            "confusion_cost": [
                [0 if i == j else 1 for j in range(5)] for i in range(5)
            ],
        },
    ],
)
def test_ddp_accumulation_gradient_matches_global_batch(options):
    # Four microbatches of unequal valid lengths: two ranks x two accum steps.
    labels = torch.tensor(
        [
            [-100, -100, -100, -100, 0, -100, -100, 1],
            [-100, -100, -100, -100, 2, -100, -100, -100],
            [-100, -100, -100, -100, 4, -100, -100, 3],
            [-100, -100, -100, -100, 1, -100, -100, -100],
        ]
    )
    x = torch.randn(4, 8, 5, requires_grad=True)
    baseline = state_loss(x, labels, options)
    grad = torch.autograd.grad(baseline, x)[0]
    n = (labels != -100).sum()
    # Swift multiplies by world size, then DDP averages the rank gradients.
    simulated = sum(
        state_loss(x[i : i + 1], labels[i : i + 1], options, n) * 2 / 2
        for i in range(4)
    )
    torch.testing.assert_close(torch.autograd.grad(simulated, x)[0], grad)


def test_transition_boundary_does_not_cross_samples():
    logits = torch.zeros(2, 8, 5)
    labels = torch.tensor(
        [
            [-100, -100, -100, -100, 1, -100, -100, 2],
            [-100, -100, -100, -100, 4, -100, -100, 4],
        ]
    )
    base = state_loss(logits, labels)
    torch.testing.assert_close(
        state_loss(logits, labels, {"transition_weight": 2}), base * 1.25
    )


def test_vectorized_transition_weight_matches_reference_across_gaps_and_short_seq():
    torch.manual_seed(7)
    labels = torch.tensor(
        [
            [-100, -100, -100, -100, 0, -100, -100, 1, -100, -100, 1, -100, -100, 2],
            [-100, -100, -100, -100, 1, -100, -100, -100, -100, -100, 2, -100, -100, 3],
            [-100, -100, -100, -100, 4, -100, -100, 4, -100, -100, -100, -100, -100, -100],
        ]
    )
    logits = torch.randn(3, 14, 5)
    shifted = labels[:, 1:]
    valid = shifted != -100
    ref_ce = F.cross_entropy(logits[:, :-1][valid].float(), shifted[valid], reduction="none")
    ref_boundary = torch.zeros_like(valid)
    for row in range(labels.shape[0]):
        pos = valid[row].nonzero(as_tuple=True)[0]
        changed = (shifted[row, pos[1:]] != shifted[row, pos[:-1]]) & (
            pos[1:] - pos[:-1] == 3
        )
        ref_boundary[row, pos[1:]] = changed
    ref_loss = (ref_ce * torch.where(ref_boundary[valid], 2.5, 1.0)).sum() / valid.sum()
    torch.testing.assert_close(
        state_loss(logits, labels, {"transition_weight": 2.5}), ref_loss
    )
    # Short sequence (shifted length <= 3) has no transitions and must not error.
    short_logits = torch.randn(1, 4, 5)
    short_labels = torch.tensor([[-100, -100, -100, 2]])
    torch.testing.assert_close(
        state_loss(short_logits, short_labels, {"transition_weight": 3.0}),
        state_loss(short_logits, short_labels),
    )


@pytest.mark.parametrize("mode", ["raw", "argmax"])
def test_closed_loop_ignores_reference_states_and_save_reload(tmp_path, mode):
    cfg = tiny_config()
    model = SoulXQwen3ForStatePrediction(cfg).eval()
    ids = torch.tensor([encode_sequence(sequence(), cfg.soulx_layout)["input_ids"]])
    predicted, logits = model.closed_loop_decode(ids, finalize_mode=mode)
    if mode == "argmax":
        assert torch.equal(predicted, logits.argmax(-1))
    changed = ids.clone()
    changed[:, 4::3] = cfg.soulx_layout["state_token_ids"][4]
    torch.testing.assert_close(
        model.closed_loop_decode(changed, finalize_mode=mode)[1], logits
    )
    # Cache-based decoding equals a full forward with generated-state history.
    replay = ids.clone()
    replay[:, 4::3] = torch.tensor(cfg.soulx_layout["state_token_ids"])[predicted]
    with torch.no_grad():
        torch.testing.assert_close(
            model(replay).logits[:, 3::3], logits, atol=1e-5, rtol=1e-4
        )
    model.save_pretrained(tmp_path)
    loaded = SoulXQwen3ForStatePrediction.from_pretrained(tmp_path).eval()
    torch.testing.assert_close(
        loaded.closed_loop_decode(ids, finalize_mode=mode)[1], logits
    )


def test_validation_argmax_after_reference_nonidle(tmp_path, monkeypatch):
    from soulx_swift.evaluate import main

    model = SoulXQwen3ForStatePrediction(tiny_config()).eval()
    with torch.no_grad():
        model.state_head.weight.zero_()  # every argmax is idle, including after nonidle
    model.save_pretrained(tmp_path / "model")
    data, output = tmp_path / "val.jsonl", tmp_path / "metrics.json"
    data.write_text(json.dumps({"sequence": sequence(states=(1, 0))}))
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            "--model",
            str(tmp_path / "model"),
            "--data",
            str(data),
            "--output",
            str(output),
            "--device",
            "cpu",
            "--finalize-mode",
            "argmax",
        ],
    )
    main()
    report = json.loads(output.read_text())
    assert report["finalize_mode"] == "argmax"
    for key in (
        "confusion_true_by_predicted",
        "teacher_forced_confusion_true_by_predicted",
    ):
        assert report[key][0] == report[key][1] == [1, 0, 0, 0, 0]


def test_full_export_optional_projector(tmp_path):
    src, out = tmp_path / "base", tmp_path / "out"
    tokenizer = tiny_tokenizer()
    cfg = tiny_config()
    del cfg.soulx_layout
    del cfg.soulx_loss
    cfg.vocab_size = 10  # Legacy layout: tokenizer has audio IDs outside the table.
    Qwen3ForCausalLM(cfg).save_pretrained(src)
    tokenizer.save_pretrained(src)
    torch.save({"codebook.weight": torch.randn(8, 6)}, tmp_path / "codebook.pt")
    args = Namespace(
        model=str(src),
        output=str(out),
        glm_tokenizer=str(tmp_path / "codebook.pt"),
        codebook_key="codebook.weight",
        soulx_checkpoint=None,
        lora_alpha=None,
        projector_checkpoint=None,
        projector_prefix="audio_projector.",
        seed=42,
        loss_config=None,
        dtype="float32",
        device="cpu",
        projection_batch_size=3,
    )
    prepare(args)
    result = SoulXQwen3ForStatePrediction.from_pretrained(out)
    assert (
        result.config.soulx_export["projector_initialization"]
        == "random_projector_seed_42"
    )
    assert result.get_input_embeddings().num_embeddings >= len(tokenizer)
    with pytest.raises(ValueError, match="overwrite"):
        prepare(args)


def test_prepare_reuses_audio_rows_and_guards_tokenizer_overrides(tmp_path):
    tok = tiny_tokenizer()
    n = len(tok)
    ids = make_layout(tok, 8)["audio_token_ids"]
    src = tmp_path / "base"
    cfg = tiny_config()
    del cfg.soulx_layout  # An ordinary HF backbone only has its tokenizer as evidence.
    Qwen3ForCausalLM(cfg).save_pretrained(src)
    tok.save_pretrained(src)
    codes = tmp_path / "codes.pt"
    torch.save({"codebook.weight": torch.randn(8, 6)}, codes)
    projector = tmp_path / "projector.pt"
    torch.save(EncoderProjector(6, 16, 12).state_dict(), projector)
    args = Namespace(
        model=str(src),
        glm_tokenizer=str(codes),
        codebook_key=None,
        soulx_checkpoint=None,
        projector_checkpoint=str(projector),
        projector_prefix="audio_projector.",
        seed=42,
        loss_config=None,
        dtype="float32",
        device="cpu",
        projection_batch_size=4,
    )

    def export(name):
        out = tmp_path / name
        args.output = str(out)
        prepare(args)
        model = SoulXQwen3ForStatePrediction.from_pretrained(out)
        audit = json.loads((out / "soulx_export.json").read_text())["audio_vocabulary"]
        assert model.config.soulx_export["audio_vocabulary"] == audit
        assert audit["rows_after"] == model.get_input_embeddings().num_embeddings
        active_ids = model.config.soulx_layout["audio_token_ids"]
        assert audit["id_range_after"] == [min(active_ids), max(active_ids)]
        return audit, active_ids

    audit, active_ids = export("reused")
    assert active_ids == ids
    assert audit["rows_before"] == audit["rows_after"] == n
    assert audit["prefix"] == "audio" and audit["added_tokens"] == 0
    assert audit["families_before"] == {
        "audio": {"count": 8, "id_range": [min(ids), max(ids)]}
    }

    args.audio_prefix = "glm_audio"
    with pytest.raises(ValueError, match="allow-new-audio-family"):
        export("accidental")
    assert not Path(args.output).exists()
    args.allow_new_audio_family = True
    audit, extra_ids = export("intentional")
    assert extra_ids == list(range(n, n + 8))
    assert audit["rows_after"] == n + 8 and audit["added_tokens"] == 8

    # A replacement tokenizer can have the same length but no audio names.
    vocab = {f"ordinary_{i}" if i in ids else t: i for t, i in tok.get_vocab().items()}
    replacement = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<pad>",
    )
    replacement.save_pretrained(tmp_path / "replacement")
    args.audio_prefix = None
    args.allow_new_audio_family = False
    args.tokenizer = str(tmp_path / "replacement")
    with pytest.raises(ValueError, match="remaps the backbone"):
        export("mismatched")
    assert not Path(args.output).exists()
    args.allow_new_audio_family = True
    audit, _ = export("explicit_remap")
    assert audit["families_before"] == {}
    assert audit["backbone_families"]["audio"]["id_range"] == [min(ids), max(ids)]
    args.allow_new_audio_family = False
    # First registration on a backbone with no audio family is still supported.
    replacement.save_pretrained(src)
    audit, active_ids = export("first")
    assert active_ids == extra_ids and audit["families_before"] == {}
    assert audit["reused_tokens"] == 0 and audit["added_tokens"] == 8


def test_partial_audio_family_without_code_zero_is_reused():
    from soulx_swift.data import audio_families, choose_audio_prefix

    families = audio_families({"<|glm_audio_4|>": 18}, 8)
    assert choose_audio_prefix(families, 8) == "glm_audio"
    complete = dict(enumerate(range(8)))
    with pytest.raises(ValueError, match="choose --audio-prefix"):
        choose_audio_prefix({"audio": complete, "glm_audio": complete}, 8)


def test_pretrained_projector_and_dense_checkpoint_are_preserved():
    cfg = tiny_config()
    base = Qwen3ForCausalLM(cfg)
    projector = EncoderProjector(6, 16, 12)
    state = {"llm." + k: v.clone() for k, v in base.state_dict().items()}
    state.update(
        {"audio_projector." + k: v.clone() for k, v in projector.state_dict().items()}
    )
    loaded = restore_backbone(Qwen3ForCausalLM(cfg), state)
    for key, value in base.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)
    projected = load_projector(state, 6, 16)
    codes = torch.randn(8, 6)
    torch.testing.assert_close(projected(codes), projector(codes))
    with pytest.raises(RuntimeError):
        load_projector(state, 7, 16)


def test_legacy_lora_merges_to_identical_backbone():
    peft = pytest.importorskip("peft")
    cfg = tiny_config()
    model = peft.get_peft_model(
        Qwen3ForCausalLM(cfg),
        peft.LoraConfig(
            task_type="CAUSAL_LM",
            r=2,
            lora_alpha=4,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
        ),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.normal_()
    model.eval()
    ids = torch.tensor([[3, 4, 10, 11]])
    with torch.no_grad():
        reference = model(ids).logits
    legacy = {"llm." + k: v.clone() for k, v in model.state_dict().items()}
    merged = restore_backbone(Qwen3ForCausalLM(cfg), legacy, lora_alpha=4).eval()
    with torch.no_grad():
        torch.testing.assert_close(merged(ids).logits, reference, atol=1e-5, rtol=1e-4)
    assert not any("lora" in name for name, _ in merged.named_parameters())


def test_token_aliases_unused_vocab_and_legacy_layout(tmp_path):
    from soulx_swift.data import full_vocab_labels, row_sequence
    from soulx_swift.prepare import load_codebook

    tok = tiny_tokenizer()
    layout = make_layout(tok, 8)
    text = sequence().replace("<|audio_", "<|glm_audio_")
    encoded = encode_sequence(row_sequence({"text": text}), layout)
    assert encoded == encode_sequence(sequence(), layout)
    labels = full_vocab_labels(encoded, layout)
    assert labels[1] == layout["header_token_ids"][1]
    assert labels[4::3] == layout["state_token_ids"][:3]
    assert labels[2:4] == [-100, -100]
    src, ref = tmp_path / "base", tmp_path / "state_llm"
    cfg = tiny_config()
    del cfg.soulx_layout
    cfg.vocab_size = len(tok)
    base = Qwen3ForCausalLM(cfg)
    base.save_pretrained(src)
    tok.add_tokens([f"unused{i}" for i in range(24)])
    tok.save_pretrained(src)
    codes = torch.randn(8, 6)
    path = tmp_path / "legacy.pth"
    state = {"llm." + k: v for k, v in base.state_dict().items()}
    state["glm_tokenizer.codebook.weight"] = codes
    state.update(
        {
            "audio_projector." + k: v
            for k, v in EncoderProjector(6, 16, 12).state_dict().items()
        }
    )
    torch.save(state, path)
    torch.testing.assert_close(load_codebook(path), codes)
    args = Namespace(
        model=str(src),
        output=str(tmp_path / "out"),
        glm_tokenizer=str(path),
        codebook_key=None,
        soulx_checkpoint=str(path),
        legacy_tokenizer=str(ref),
        lora_alpha=64,
        projector_checkpoint=None,
        projector_prefix="audio_projector.",
        seed=42,
        loss_config=None,
        dtype="float32",
        device="cpu",
        projection_batch_size=4,
    )
    alternate = tiny_tokenizer()
    alternate.add_tokens([f"<|glm_audio_{i}|>" for i in range(8)])
    alternate.save_pretrained(ref)
    with pytest.raises(ValueError, match="Legacy tokenizer mismatch"):
        prepare(args)
    tok.save_pretrained(ref)
    prepare(args)
    assert (
        SoulXQwen3ForStatePrediction.from_pretrained(args.output).config.vocab_size
        == cfg.vocab_size
        < len(tok)
    )

    # Legacy projector-based models may have native audio IDs above their table.
    old_rows = max(layout["header_token_ids"] + layout["state_token_ids"]) + 1
    for k in ("llm.model.embed_tokens.weight", "llm.lm_head.weight"):
        state[k] = state[k][:old_rows].clone()
    torch.save(state, path)
    args.output = str(tmp_path / "from-unexpanded")
    prepare(args)
    assert (
        SoulXQwen3ForStatePrediction.from_pretrained(args.output).config.vocab_size
        == cfg.vocab_size
    )


def test_biased_native_feedback_and_new_segment_parity():
    from soulx_swift.model import NativeBlockDecoder
    from soulx_swift.turns import StateStream

    cfg = tiny_config()
    model = SoulXQwen3ForStatePrediction(cfg).eval()
    ids = torch.tensor([encode_sequence(sequence(), cfg.soulx_layout)["input_ids"]])
    decoder = NativeBlockDecoder(model, complete_bias=100.0)
    policy = StateStream(240, reset_decoder=decoder.start_segment)
    policy.start_segment()
    states, logits = model.closed_loop_decode(ids, complete_bias=100.0)
    assert states.tolist() == [[2, 2, 2]]
    for i in range(3):
        j = 2 + 3 * i
        state, raw = decoder.push(ids[:, j : j + 2])
        torch.testing.assert_close(raw, logits[:, i])
        reported, _ = policy.observe(state.item(), 200 + 160 * i)
        if i == 0:
            assert reported == 1
    replay_ids = ids.clone()
    replay_ids[:, 4::3] = cfg.soulx_layout["state_token_ids"][2]
    torch.testing.assert_close(
        model(replay_ids).logits[:, 3::3], logits, atol=1e-5, rtol=1e-4
    )
    policy.start_segment(1000)
    _, raw = decoder.push(ids[:, 2:4])
    torch.testing.assert_close(raw, logits[:, 0])
    assert policy.deadline_ms is None
