# GLM WhisperVQ + Qwen3-0.6B 五态 woASR

在线推理策略工作台见 [docs/评测接口与工作台.md](docs/评测接口与工作台.md)：运行服务后打开 `/config`，可保存后处理策略、启动 Manifest 单条/批量运行、查看已有统计；外部详细评测 UI 通过 `/v1/decision` WebSocket 获取对外五态和端点事件。各策略及表格 FSM 的含义见 [docs/推理与后处理策略概览.md](docs/推理与后处理策略概览.md)。训练代码冻结边界见 [docs/训练冻结边界.md](docs/训练冻结边界.md)，已做的行为测试和未验证范围见 [docs/策略验证记录.md](docs/策略验证记录.md)。

> **本目录是 v6 重构版**：推理/后处理已拆分为 `runtime/policy`（开关集中在
> `config/turn_policy.json`），训练代码在 `swift_training/`（`training/` 为旧路径链接）；默认配置与原版 v6 逐条一致
> （800×2 hold，1600/1600 outcomes 相同）。上游 2026-12-01 的新策略已合入，
> 详见 [REFACTORED.md](REFACTORED.md) 与 [推理架构](docs/inference_architecture.md)。


主线使用 GLM-4-Voice / WhisperVQ 和 Qwen3-0.6B。每 160 ms 输入两个离散音频码，预测一个状态。准备模型时将 projector 对整个码本的输出写入 Qwen 输入 embedding 表。训练使用五类纯 CE 和 ms-swift 全参微调，支持多卡和 DeepSpeed ZeRO-2。

**目录已按用途拆分**：`runtime/` 保存在线推理与后处理，`evaluation/` 保存离线评测；`soulx_swift/` 保留训练/推理共用的模型与数据契约，以及旧导入路径兼容层；训练代码在 `swift_training/`（`training/` 为旧路径链接；逻辑未改）。在线生效配置为 `config/policy/inference_policy.json`；`config/turn_policy.json` 是可提交的样例和离线入口，可用 `--turn-config` / `--preset` 注入。

- [推理/后处理/评测架构与策略配置](docs/inference_architecture.md)
- [重构计划与 S01–S37 策略全量清单](docs/refactor_plan.md)
- [模型准备、数据转换、训练与推理评估](docs/swift_woasr.md)
- [为什么先改数据契约，再考虑改 loss](docs/training_decisions.md)
- [160 ms 闭环推理、确认窗与 EasyTurn 配对评测](docs/turn_inference.md)
- [旧 runtime 对齐实验：Silero 预卷、轮次重置、raw-complete 门控与 FSM](docs/turn_inference.md#旧-runtime-对齐实验)
- [默认纯 CE 配置](config/swift_loss.json)
- [验证范围](VALIDATION.json)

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
  --data val.jsonl --output closed_loop.json --device cuda --dtype bfloat16
python -m soulx_swift.eval_easyturn --model "$CHECKPOINT" --data "$GLM_MANIFEST" \
  --output easyturn_glm_sweep --device cuda --dtype bfloat16 \
  --bias 0 .75 1 1.25 1.5 1.75 2 --hold-ms 0 160 240 --draws 5000
python -m pytest tests -q
# 另行运行真实 CLI 集成测试，需要允许 localhost torchrun 通信：
RUN_SWIFT_INTEGRATION=1 python -m pytest tests -q
```

`evaluate` 在带逐块标签的验证集上输出五态召回与混淆矩阵。`eval_easyturn` 输出接话、抢话、漏判和误打断四项指标、逐录音预测及配对 bootstrap 区间。用 `soulx_swift.encode_glm` 可以直接把 EasyTurn-zh 音频包转为评测输入。主表默认按实际音频确认时刻评分，包含 hold 延迟。人声恢复撤销候选时，默认将反馈改写为 incomplete，回滚 KV 并重放已处理的后续块。`--cancel-feedback nonidle` 可切换为 nonidle。每个配置都输出候选、撤销、确认记录，以及 incomplete/backchannel 各自的误打断数。命令和输出字段见[推理与评测说明](docs/turn_inference.md)。

## 单条 WAV 推理（五分类 checkpoint）

`checkpoint-27759` 这类 `SoulXQwen3ForStatePrediction` 五分类权重可以直接在本仓库做闭环推理，不需要先跑 `eval_easyturn` 的 manifest 流程：

```bash
python -m soulx_swift.infer_wav \
  --model /data/s00930307/2012_training/output/light_v1_main5class_1ep/checkpoint-27759 \
  --wav sample.wav \
  --bias 1.25 --hold-ms 0 \
  --output result.json
```

- 输入必须是 16 kHz 单声道 PCM16 WAV；默认尾部补 600 ms 静音（`--trailing-ms`）。
- 每 160 ms 输出一个五态，`--output` 写逐块状态、五类概率和 candidate/confirm/cancel 事件。
- `--bias` 加在 complete 类 logit 上。该 checkpoint 是 1 epoch 的 v1 权重，bias 0 时几乎全程 `nonidle`；`--bias 1.25` 才能在句尾报 complete，实际使用需按数据扫参。
- `--hold-ms`、`--cancel-feedback`、`--minimal-fsm`/`--fsm-table`、`--nonidle-min-complete-prob`、`--raw-complete-threshold` 与 `eval_easyturn` 含义一致。
- 提码器优先从 `PYTHONPATH` 上的 `models.glm_4_voice...` 导入；没有时用 `--speech-tokenizer-root` 指向包含 `speech_tokenizer/` 的本地 runtime（默认 `/data_103/s00930307/2012_model/StreamingStateModel/runtime`）。

示例（`complete_real_001.wav`，参考句尾 3.136 s）：

```text
   0       40ms  nonidle ...
  19     3080ms  nonidle ...
  20     3240ms  complete    reported=complete
EVENT candidate block=20 event_ms=3240 available_ms=3400.0
EVENT confirm   block=20 event_ms=3240 available_ms=3400.0
```

## Validation and provenance

2026-11-26：19 项测试通过，包括单/双进程 CPU 训练、验证、保存、恢复与含未知参考块的闭环评估；所有参数可训练。没有用真实语音权重完成训练效果对照，也没有实测 CUDA/NCCL/DeepSpeed 吞吐。

本仓库是独立训练实现/迁移包，源于 [Soul-AILab/SoulX-Duplug](https://github.com/Soul-AILab/SoulX-Duplug) 的本地 woASR 修改；不是官方发布。原仓库历史、旧 Lightning/原始音频推理入口保留在原工作目录。训练及离散码推理可独立运行。可选的 WAV 提码命令从原仓库导入 WhisperVQ 编码器，使用本地 GLM tokenizer 权重。

Apache-2.0；上游来源和改动见 [NOTICE](NOTICE)。
