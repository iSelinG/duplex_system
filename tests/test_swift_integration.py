"""Opt-in real Swift CLI train/eval/save/resume smoke test on a tiny CPU Qwen3.

RUN_SWIFT_INTEGRATION=1 python -m pytest tests/test_swift_integration.py -q
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from test_swift_woasr import sequence, tiny_config, tiny_tokenizer

from soulx_swift.data import STATE_TOKENS, UNKNOWN_STATE
from soulx_swift.model import SoulXQwen3ForStatePrediction
from soulx_swift.prepare_intent import prepare_intent

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_SWIFT_INTEGRATION") != "1", reason="opt-in Swift CLI integration"
)
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "world_size,intent", [(1, False), (2, False), (1, True), (2, True)]
)
def test_swift_cli_full_train_eval_save_resume(tmp_path, world_size, intent):
    pytest.importorskip("swift")
    torch.manual_seed(42)
    model = SoulXQwen3ForStatePrediction(tiny_config())
    original_embed = model.get_input_embeddings().weight.detach().clone()
    original_head = model.state_head.weight.detach().clone()
    model.save_pretrained(tmp_path / "model")
    tiny_tokenizer().save_pretrained(tmp_path / "model")
    (tmp_path / "model" / "soulx_export.json").write_text("{}\n")
    if intent:
        prepare_intent(tmp_path / "model", tmp_path / "intent")
        original_head = original_head[:4]
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "content": sequence(states)
                            if intent
                            else sequence(states).replace(
                                STATE_TOKENS[1], UNKNOWN_STATE
                            ),
                        }
                    ]
                }
            )
            + "\n"
            for states in (
                [(1, 1, 2), (1, 3), (4, 0), (4, 4, 0, 0)]
                if intent
                else [(0, 1, 2), (1, 3), (4,), (0, 4, 2)]
            )
            * 2
        )
    )
    env = {
        **os.environ,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        "MODEL": str(tmp_path / ("intent" if intent else "model")),
        "WOASR_BACKEND": "glm_intent" if intent else "glm",
        "TRAIN_DATA": str(data),
        "VAL_DATA": str(data),
        "OUTPUT_DIR": str(tmp_path / "train"),
        "MAX_STEPS": "2",
        "SAVE_STEPS": "1",
        "EVAL_STEPS": "1",
        "GRAD_ACC": "2",
        "DEEPSPEED": "none",
        "NPROC_PER_NODE": str(world_size),
        "NUM_WORKERS": "0",
        "TORCH_DTYPE": "float32",
        "OMP_NUM_THREADS": "1",
        "ACCELERATE_USE_CPU": "true",
        "ACCELERATE_TORCH_DEVICE": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
        "USE_HF": "1",
        "HF_HUB_OFFLINE": "1",
        "MODELSCOPE_CACHE": str(tmp_path / "cache"),
        "HF_HOME": str(tmp_path / "hf"),
        "MPLCONFIGDIR": str(tmp_path / "mpl"),
    }
    command = [
        "bash",
        str(ROOT / "launch_swift.sh"),
        "--use_cpu",
        "true",
        "--bf16",
        "false",
        "--fp16",
        "false",
        "--add_version",
        "false",
        "--dataset_num_proc",
        "1",
        "--ddp_backend",
        "gloo",
        "--device_map",
        "cpu",
    ]
    env.pop("SOULX_LOSS_CONFIG", None)
    if intent:
        env["BATCH_SIZE"] = "2"
        env["EVAL_BATCH_SIZE"] = "2"
    elif world_size == 2:
        costs = [[0] * 5 for _ in range(5)]
        costs[3][2] = 1
        loss_config = {
            "class_weights": [1, 1, 2, 2, 1],
            "focal_gamma": 0.5,
            "transition_weight": 1.5,
            "confusion_scale": 0.1,
            "confusion_cost": costs,
        }
        loss_path = tmp_path / "loss.json"
        loss_path.write_text(json.dumps(loss_config))
        env["SOULX_LOSS_CONFIG"] = str(loss_path)
        env["BC_PREFIX_NONIDLE_PROB"] = "0.5"
        env["BC_BOUNDARY_EXTEND"] = "1"
    result = subprocess.run(
        command,
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    (tmp_path / "train.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, (result.stdout + result.stderr)[-18000:]
    checkpoint = tmp_path / "train" / "checkpoint-2"
    trained = SoulXQwen3ForStatePrediction.from_pretrained(checkpoint)
    assert not torch.equal(trained.get_input_embeddings().weight, original_embed)
    assert not torch.equal(trained.state_head.weight, original_head)
    if intent:
        assert trained.state_head.out_features == 4
        assert trained.intent_head.weight.abs().sum().item() > 0
        assert "eval_state_ce" in result.stdout + result.stderr
        assert "eval_intent_bce" in result.stdout + result.stderr
        assert "eval_intent_coverage" in result.stdout + result.stderr
    elif world_size == 2:
        assert trained.config.soulx_loss == loss_config
        assert trained.config.soulx_history == {
            "bc_prefix_nonidle_prob": 0.5,
            "bc_prefix_max_blocks": 0,
            "bc_boundary_extend": True,
        }
    assert (checkpoint / "soulx_export.json").exists()
    assert (
        json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] == 2
    )
    env.update(RESUME_FROM_CHECKPOINT=str(checkpoint), MAX_STEPS="3")
    result = subprocess.run(
        command,
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    (tmp_path / "resume.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, (result.stdout + result.stderr)[-18000:]
    assert (tmp_path / "train" / "checkpoint-3").exists()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "soulx_swift.evaluate",
            "--model",
            str(checkpoint),
            "--data",
            str(data),
            "--output",
            str(tmp_path / "closed_loop.json"),
            "--device",
            "cpu",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "closed_loop.json").read_text())
    assert report["samples"] == 8
    assert report["ignored_blocks"] == (0 if intent else 4)
    if intent:
        assert len(report["state_order"]) == 4
        assert report["intent"]["version"] == 2
        assert report["intent"]["supervised_blocks"] == 22
        for group in ("onset", "terminal"):
            assert sum(map(sum, report["intent"][group + "_true_by_predicted"])) == 8
