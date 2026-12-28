# GLM WhisperVQ + Qwen3-0.6B woASR

本分支支持[四态与独立话权头的训练、推理及对照实验](docs/turn_intent.md)。保留原五态数据中的 BC，由训练模板派生话权标签。五态 checkpoint 继续走原路径。

主线使用 GLM-4-Voice / WhisperVQ 和 Qwen3-0.6B。每 160 ms 输入两个离散音频码，预测一个状态。准备模型时将 projector 对整个码本的输出写入 Qwen 输入 embedding 表。训练使用五类纯 CE 和 ms-swift 全参微调，支持多卡和 DeepSpeed ZeRO-2。

- [模型准备、数据转换、训练与推理评估](docs/swift_woasr.md)
- [为什么先改数据契约，再考虑改 loss](docs/training_decisions.md)
- [160 ms 闭环推理、确认窗与 EasyTurn 配对评测](docs/turn_inference.md)
- [API 五态标签训练后的推理与 hold](docs/turn_inference.md#api-五态标签)
- [旧 runtime 对齐实验（FSM 候选概率、跨轮 hold、complete 即时收轮）](docs/turn_inference.md#旧-runtime-对齐实验)
- [默认纯 CE 配置](config/swift_loss.json)
- [五分类 FSM 配置（保留 nonidle -> backchannel）](config/fsm_5class.json)
- [验证范围](VALIDATION.json)

> **近期工程加固说明**：`soulx_swift/encode_glm.py` 默认校验 `WhisperVQEncoder` 的 `quantize_causal_block_size == 12`（防止直接拉取 HuggingFace 默认 `200` 导致编码失配，可通过 `--causal-block-size 0` 显式跳过）；`soulx_swift/loss.py` 的 `transition_weight` 已改为无循环纯张量向量化实现；`soulx_swift/prepare.py` 的 legacy 分支已统一复用 `audio_families` / `choose_audio_prefix`。

## Quick start

在单独的 Python 环境中安装匹配 CUDA 的 PyTorch，再安装：

```bash
pip install -r requirements-swift.txt
python -m soulx_swift.prepare \
  --model pretrained_models/Qwen3-0.6B \
  --glm-tokenizer pretrained_models/glm-4-voice-tokenizer \
  --output pretrained_models/Qwen3-0.6B-woasr-native --loss-config config/swift_loss.json
```

projector 权重可通过 `--projector-checkpoint` 选择，不提供时为固定随机种子初始化；继承旧 SoulX 模型请使用文档中的 `--soulx-checkpoint` 选项。

```bash
export MODEL=pretrained_models/Qwen3-0.6B-woasr-native
python -m soulx_swift.convert_data --model "$MODEL" --input train_raw.jsonl --output train.jsonl
python -m soulx_swift.convert_data --model "$MODEL" --input val_raw.jsonl --output val.jsonl
python -m soulx_swift.audit_data --model "$MODEL" \
  --train train.jsonl --val val.jsonl --group-key recording_id --output audit.json

CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
TRAIN_DATA=train.jsonl VAL_DATA=val.jsonl \
SOULX_LOSS_CONFIG=config/swift_loss.json DEEPSPEED=zero2 bash launch_swift.sh
```

`recording_id` 应来自原始录音身份，按实际数据可换用 `conversation_id`。strict 数据的 `block_loss_mask=0` 与已有 `<|padding|>` 状态输入占位受支持；dense 五态数据保持原样。超长序列默认报错，避免静默丢弃后半段目标。可使用原有 GLM 离散码数据，或用本包的 `soulx_swift.encode_glm` 将对齐 WAV 清单转换为音频码。

```bash
export CHECKPOINT=/path/to/trained/checkpoint
python -m soulx_swift.evaluate --model "$CHECKPOINT" \
  --data val.jsonl --output closed_loop.json --device cuda --dtype bfloat16 --finalize-mode argmax
python -m soulx_swift.eval_easyturn --model "$CHECKPOINT" --data "$GLM_MANIFEST" \
  --output easyturn_glm_sweep --device cuda --dtype bfloat16 \
  --finalize-mode argmax --hold-ms 0 160 240 --draws 5000
python -m pytest tests -q
# 另行运行真实 CLI 集成测试，需要允许 localhost torchrun 通信：
RUN_SWIFT_INTEGRATION=1 python -m pytest tests -q
```

`evaluate` 在带逐块标签的验证集上输出五态召回与混淆矩阵。`eval_easyturn` 输出接话、抢话、漏判和误打断四项指标。上例适用于 API 标注训练的模型，每块最高分状态直接进入下一块历史，hold 只控制何时发出回复事件。去掉 `--finalize-mode argmax` 可复现默认的旧版 raw 裁决。主表按实际确认时刻评分，包含 hold 延迟。各配置分别记录候选、撤销、确认和两类负样本的误打断数。详见[推理与评测说明](docs/turn_inference.md)。

## Validation and provenance

2026-11-26：19 项测试通过，包括单/双进程 CPU 训练、验证、保存、恢复与含未知参考块的闭环评估；所有参数可训练。没有用真实语音权重完成训练效果对照，也没有实测 CUDA/NCCL/DeepSpeed 吞吐。

本仓库是独立训练实现/迁移包，源于 [Soul-AILab/SoulX-Duplug](https://github.com/Soul-AILab/SoulX-Duplug) 的本地 woASR 修改；不是官方发布。原仓库历史、旧 Lightning/原始音频推理入口保留在原工作目录。训练及离散码推理可独立运行。可选的 WAV 提码命令从原仓库导入 WhisperVQ 编码器，使用本地 GLM tokenizer 权重。

Apache-2.0；上游来源和改动见 [NOTICE](NOTICE)。
