# woASR：原生音频 embedding + ms-swift 全参训练

新入口是 `launch_swift.sh`。保留现有 GLM-4-Voice / WhisperVQ、两个 80 ms 音频码一个状态、五分类状态头和闭环状态回灌逻辑。原 Lightning 入口保留在原 SoulX 工作目录；独立发布包使用 `soulx_swift.model.SoulXQwen3ForStatePrediction` 加载新模型。

推荐生产基线是普通 CE；数据与 loss 的具体取舍见 [训练决策](training_decisions.md)。

## 输入和模型

```text
离线一次：GLM WhisperVQ codebook[c] -> 三层 projector -> Qwen3.embed_tokens[audio_id[c]]
训练时： [task, punctuation_off, audio_id, audio_id, state_id, ...]
                -> Qwen3 原生 input_ids 查表 -> transformer -> 五分类 state_head
监督：   [-100, -100, -100, -100, class_0_to_4, ...]
```

- audio token 对应**扩展后的 Qwen 原生整数 ID**，并非把音频强行复用成原词表中的某个汉字/英文 ID。
- 从 tokenizer 实际读取映射，保留已注册 token 的 ID；扩展模型的实体 embedding 表到足够长度。修复旧版“tokenizer 有音频 ID，但实体 embedding 表没有这些行”的差异。
- projector 只在导出阶段运行，训练不加载 GLM encoder，不逐步计算 projector，不传 `audio_masks` / 混合 `inputs_embeds`。
- `tuner_type=full`：Qwen transformer、整个输入 embedding 表和五状态 head 都可训练，无 LoRA、无冻结 projector。输出保持五分类，不计算整个扩展词表的 LM logits。
- 五状态顺序固定：`idle, nonidle, complete, incomplete, backchannel`。输入中的状态是原生 token ID；loss 中的状态是 0..4 类别。只做一次 causal shift，用状态前一个位置预测它。
- 烘焙时与 `projector(codebook)` 等价（BF16/FP16 有转换舍入误差）；开始训练后音频行独立更新，不再受原 projector 参数化约束。导出记录包含权重摘要和最大舍入误差。

## 环境

建议单独创建 Linux/CUDA 环境，先按机器安装匹配 CUDA 的 PyTorch，再安装：

```bash
pip install -r requirements-swift.txt
```

固定集成 API 为 `ms-swift==4.3.0`、`transformers==5.5.0`，不要和旧 `requirements.txt` 的 Lightning 快照直接混装。FlashAttention 可自行安装后用 `ATTN_IMPL=flash_attention_2`，默认 `sdpa`。

## 一次性准备模型

在仓库根目录运行，所有模型路径均为已下载的本地路径：

```bash
python -m soulx_swift.prepare \
  --model pretrained_models/Qwen3-0.6B \
  --glm-tokenizer pretrained_models/glm-4-voice-tokenizer \
  --output pretrained_models/Qwen3-0.6B-woasr-native \
  --loss-config config/swift_loss.json
```

`--model` 也可以是原生、尚未扩词表的 Qwen3。`--glm-tokenizer` 支持含 `codebook.weight` 的 HF safetensors 目录、分片 safetensors 目录或保存码本张量的 `.pt`。如 key 不同，用 `--codebook-key` 明确指定；不需要加载完整 Whisper encoder。

projector checkpoint **可选**：

```bash
# 已有训练好的 projector（可包含在完整 SoulX checkpoint 中）
python -m soulx_swift.prepare \
  --model pretrained_models/Qwen3-0.6B-expand_vocab_v2 \
  --glm-tokenizer pretrained_models/glm-4-voice-tokenizer \
  --projector-checkpoint /path/to/projector_or_soulx_state_dict.pt \
  --output pretrained_models/Qwen3-0.6B-woasr-native
```

不传时按 `--seed 42` 初始化与现有结构相同的随机 projector，再预计算入表；这只是初始化，不代表已学好的语音对齐。默认前缀 `audio_projector.`；单独的 projector state_dict 也支持。提供权重时严格验证维度和参数，失败不会降级到随机初始化。

完整继承旧 SoulX 的 backbone、projector、五状态 head：

```bash
python -m soulx_swift.prepare \
  --model pretrained_models/Qwen3-0.6B-expand_vocab_v2 \
  --glm-tokenizer pretrained_models/glm-4-voice-tokenizer \
  --tokenizer /path/to/original_state_llm_tokenizer \
  --soulx-checkpoint /path/to/legacy_state_dict.pt \
  --legacy-tokenizer /path/to/original_state_llm_tokenizer \
  --lora-alpha 64 \
  --output pretrained_models/Qwen3-0.6B-woasr-native
```

旧 checkpoint 含 LoRA 时会先合并 LoRA，再开始新的 full 训练；`--lora-alpha` 必须等于旧训练值。无 LoRA 可省略。如果仅传 `--projector-checkpoint`，只恢复 projector，不恢复旧 backbone/head。若同时传这两个 checkpoint，显式 projector 文件优先。

读 `.pt/.ckpt` 使用 `weights_only=True`。包含无法安全读取的自定义 Python/OmegaConf 对象时，在可信旧环境中导出普通 tensor state_dict 后使用。导出目录必须为空；不会覆盖已有模型。新模型不会在每次启动训练时重复烘焙，恢复训练直接使用已更新的 embedding 表。

## 数据

仍接收原来的 `sequence`，可含旧 ASR 文本/EOS，转换时去除文本。支持 JSONL、Parquet 和 HF 训练数据目录。先验证完整样本；超长样本默认报错，显式 `--allow-truncation` 才截取完整块。越界码本 ID、未知状态和缺失尾块直接报错。

已有 strict 数据的 `<|padding|>` 状态槽现可直接接入：音频及时间块保留，状态输入使用独立占位 ID、label=-100，不增设输出类。`block_loss_mask=0` 必须与该占位一致，不能仍放入被否决的五态候选。旧导出模型缺少 `unknown_state_token_id` 时，需要重新导出后才能使用 masked 数据；dense 五态数据仍兼容旧导出模型。

```bash
python -m soulx_swift.convert_data \
  --model pretrained_models/Qwen3-0.6B-woasr-native \
  --input example_data_fisher.jsonl \
  --output data_swift_train.jsonl --max-length 2048
```

转换会打印截断数量、masked 块数和五状态计数，并保留身份/来源元数据。格式为单条 assistant 消息，但自定义 template **不添加** ChatML、thinking 或 EOS。按对话/说话人/来源先划分 train/val，再分别转换；不要把同一长录音的相邻切片随机分到两边。正式启动要求 `VAL_DATA`；仅冒烟测试可显式设 `ALLOW_RANDOM_SPLIT=1` 按 `VAL_RATIO` 行级随机切分。`python -m soulx_swift.audit_data --help` 提供分组泄漏检查。

## 多卡 / DeepSpeed

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
MODEL=pretrained_models/Qwen3-0.6B-woasr-native \
TRAIN_DATA=data_swift_train.jsonl VAL_DATA=data_swift_val.jsonl \
DEEPSPEED=zero2 GRAD_ACC=8 BATCH_SIZE=1 \
bash launch_swift.sh
```

- 默认 `tuner_type=full`、BF16、gradient checkpointing、ZeRO-2。可设 `DEEPSPEED=none` 使用 DDP，或 `DEEPSPEED=zero3` 分片参数以进一步省显存。DeepSpeed 的分片含义见[官方 ZeRO 文档](https://github.com/deepspeedai/DeepSpeed/blob/master/docs/_tutorials/zero.md)。是否更快须在目标卡上比较吞吐和峰值显存，不能把显存节省等同于加速。
- 单机总样本 batch = `NPROC_PER_NODE * BATCH_SIZE * GRAD_ACC`；多机再乘 `NNODES`。示例为 64，不沿用旧 `accumulate_grad_batches=72`。
- 多机在所有节点运行相同命令，设置相同 `NNODES`、`MASTER_ADDR`、`MASTER_PORT` 和各自 `NODE_RANK`，模型/数据路径需各节点可访问。
- 恢复：增加 `RESUME_FROM_CHECKPOINT=ckpt/.../checkpoint-200`。模型配置保存音频 ID 映射和 loss 配置，训练 checkpoint 保存优化器等恢复状态。
- 默认不启用 packing / padding-free / sequence parallel / logits_to_keep，避免跨对话状态串接和类别标签错位；DDP 和 DeepSpeed 数据并行不受此限制。
- 学习率先用 `2e-5`；原 LoRA 的 `1e-4` 不直接搬到 full。最终需看实际数据和闭环验证。

官方扩展接口：[模型与模板注册](https://github.com/modelscope/ms-swift/blob/v4.3.0/docs/source_en/Customization/Custom-model.md)、[自定义 loss](https://github.com/modelscope/ms-swift/blob/v4.3.0/swift/loss/causal_lm.py)。

## Loss 选择

默认 `config/swift_loss.json` 为普通五分类 CE。其他项分别可开，先单独消融，暂不四项全叠。

可在导出时通过 `--loss-config` 保存初值。之后消融不必重新烘焙模型：训练命令前加 `SOULX_LOSS_CONFIG=/absolute/path/to/loss.json`，插件会验证并把该配置保存到训练 checkpoint。没有该环境变量时使用模型已有配置；恢复同一实验时保持配置一致。

| 选项 | 当前实现 | 何时值得尝试 |
|---|---|---|
| 加权 CE | `class_weights`，默认全 1 | 训练状态频次失衡且少数类召回差时优先尝试；先统计频次再给温和权重 |
| 混淆放大 | `confusion_scale * sum_j cost[y,j] * p[j]`，默认 0 | 有明确代价的定向误判，例如 incomplete 被判 complete；从闭环混淆矩阵决定方向 |
| Focal | `weight[y] * (1-p[y])^gamma * CE`，默认 gamma=0 | 大量简单 idle 帧主导训练时再试；不是所有不平衡数据都需要 |
| Transition | `transition_weight`，默认 1 | 边界漏检或事件延迟明显时，温和提高真实切换帧的监督权重 |

这里的 Transition 是**真实状态切换帧 CE/代价加权**，不是相邻预测平滑或强制转移矩阵正则。后两者可能抑制真实快速切换，不能未经验证就加入。Focal 的设计是降低简单样本的贡献；其原始证据来自目标检测，本任务收益需实测：[Focal Loss 原论文](https://arxiv.org/abs/1708.02002)。

所有项的总和除以当前优化步中的有效状态目标总数。`average_tokens_across_devices=true` 由 Swift 汇总跨卡、跨梯度累积的计数，并补偿 DDP 平均。类别权重不按每张卡临时归一化，建议按训练集频次归一到期望权重约为 1，以免无意改变梯度尺度。

旧目标是每个小批次的 `sum_c weight[c] * mean(CE_c)`，新目标是目标级别的加权均值，两者并不等价；旧 `0.08/0.09/0.24/0.13/0.006` 不应直接解释成新类别频率权重。

## Backchannel 闭环历史挽回扰动（可选）

纯 Teacher Forcing 训练中，独立附和段的前驱历史恒为 `<|user_backchannel|>`；若闭环推理首块因词未说完先输出 `nonidle`，后续块可能因未见过 `nonidle -> backchannel` 历史而被锁死。仅在 `WOASR_BACKEND=glm` 下，可通过环境变量或 `SOULX_HISTORY_CONFIG`（预设见 `config/swift_history_bc.json`）开启输入历史扰动，设置会同步写入训练 checkpoint 的 `config.json`（`soulx_history`）：

| 参数 / 环境变量 | JSON 字段 | 默认 | 作用 |
|---|---|---|---|
| `BC_PREFIX_NONIDLE_PROB` | `bc_prefix_nonidle_prob` | `0.0` | 训练期（`model.train()`）对每个独立 `backchannel` 连续段，按该概率将其严格前缀 `1..L-1` 块的**输入历史 token** 替换为 `<|user_nonidle|>`；监督目标 `labels` 仍保持 `backchannel`，且至少保留末块为 `<|user_backchannel|>`（绝不制造 `nonidle -> idle`），验证/推理（`model.eval()`）严格不触发 |
| `BC_PREFIX_MAX_BLOCKS` | `bc_prefix_max_blocks` | `0` | 前缀替换最大块数上限；`0` 表示不额外截断（最多替换 `L-1` 块） |
| `BC_BOUNDARY_EXTEND` | `bc_boundary_extend` | `false` (`0`) | 编码阶段将独立 `backchannel` 段后紧邻的首个受监督静音 `idle` 边界块提升为 `backchannel`（不影响 `BC -> nonidle` 附和前缀段），使单块极短附和与发声期全 `nonidle` 历史也能在话音刚落的静音边界块挽回为 `backchannel` |

示例：

```bash
BC_PREFIX_NONIDLE_PROB=0.6 BC_BOUNDARY_EXTEND=1 \
SOULX_LOSS_CONFIG=config/swift_loss.json \
MODEL=pretrained_models/Qwen3-0.6B-woasr-native \
TRAIN_DATA=data_swift_train.jsonl VAL_DATA=data_swift_val.jsonl \
NPROC_PER_NODE=8 DEEPSPEED=zero2 bash launch_swift.sh
```

## 验证与使用

Swift 自带 eval 为 teacher-forced loss/accuracy。最终选择 checkpoint 和 loss 方案应补闭环验证：

```bash
python -m soulx_swift.evaluate \
  --model ckpt/swift_woasr/.../checkpoint-200 \
  --data data_swift_val.jsonl --output closed_loop.json \
  --device cuda --dtype bfloat16 --finalize-mode argmax
```

上例适用于 API 标注训练的模型。teacher-forced 和闭环验证均取五类原始分数的最大值。省略 `--finalize-mode argmax` 时沿用旧 raw 规则，遇到 `nonidle → idle` 时在 complete/incomplete 中选分数较高的一类。

输出五分类混淆矩阵、precision/recall/F1、事件 F1、匹配事件的有符号和绝对平均延迟，以及截断数量。teacher-forced 使用参考历史，闭环验证使用预测历史，每条样本的上下文连续。未知参考块跳过计分，事件只在连续已知区间内匹配。事件匹配容差默认 ±2 块（320 ms），延迟按预测与标签的块位置计算。

```bash
python -m pytest tests/test_swift_woasr.py tests/test_supervision_contract.py -q
RUN_SWIFT_INTEGRATION=1 python -m pytest tests/test_swift_integration.py -q
```

本地测试使用微型随机 Qwen3 验证查表等价、音频行/状态头梯度、因果标签、各 loss 的累积梯度、闭环无标签泄漏、保存重载；真实 CLI 集成检查 full 训练、eval、checkpoint 和恢复。GPU/NCCL、DeepSpeed ZeRO-2/3 的吞吐与稳定性仍需目标训练机实测，不是本地 CPU 测试的结论。

### 2026-11-26 本地验证记录

- 单元与契约测试：17 passed，包含随机/已训练 projector、实际扩表、旧 dense/LoRA checkpoint 恢复与合并、五种 loss 配置的梯度归一化、mask 与历史输入一致性、原子转换、分组泄漏检测和事件间隙处理。
- `tests/test_swift_integration.py`：2 passed，分别运行 1/2 个 CPU 进程的真实 `swift sft`；每组训练两步、评估、保存，再从 checkpoint 续训至第三步，并运行闭环评估 CLI。两组均包含 masked 状态；双进程组额外启用了所有可选 loss 开关，检查保存后的配置。
- Swift 日志确认 `100.0000%` 参数可训练；输入 embedding 和状态头权重发生更新。
- 测试环境：Python 3.12、torch 2.11.0、transformers 5.5.0、ms-swift 4.3.0。CPU 测试显式设置 `ACCELERATE_TORCH_DEVICE=cpu` 与 `--device_map cpu`，防止本机 MPS 自动选卡及 `cpu:0` 优化器恢复问题。
- Ruff、shell 语法、`git diff --check` 通过。未使用真实语音权重评估效果，未测 CUDA/NCCL/DeepSpeed 性能。

### 现有数据、state_llm 与目标函数

`convert_data` 接受 JSONL 的 text、sequence 或一条 assistant message，两种音频拼写按码本下标映射到所选 tokenizer 的同一原生行。例如：

```bash
python -m soulx_swift.prepare --model /models/qwen3 --tokenizer /models/state_llm \
  --legacy-tokenizer /models/state_llm --audio-prefix glm_audio \
  --soulx-checkpoint /weights/original.pth --glm-tokenizer /weights/original.pth \
  --lora-alpha 64 --output prepared_model/from_legacy
python -m soulx_swift.convert_data --model prepared_model/from_legacy --input v3_full.jsonl --output train.swift.jsonl
```

导出会核对原始 checkpoint tokenizer 的全部音频码、header 和五态 ID，按实际输入 ID、原模型行数和继承的权重行数分配表。若扩展 tokenizer 缺少未知状态符号，且原模型内已有独立的 FIM padding 行，导出器可用该行表示遮罩历史，映射记录在 soulx_layout。带两套完整音频符号的 tokenizer 可通过 --audio-prefix 指定。原始 tokenizer 可以放在 .pth 同目录或传 --legacy-tokenizer。换词表进行新实验时使用独立输出目录。

默认复用已有的完整音频词族。只有一个不完整词族时，保留已有 ID 并补齐缺码；首次准备普通 Qwen 时创建一套。已有 `glm_audio_` 时指定 `--audio-prefix audio` 会在扩表前报出预计行数；确实要新建第二套时，另加 `--allow-new-audio-family`。通过 `--tokenizer` 更换映射时，导出器会对照底模保存的 `soulx_layout` 或随附 tokenizer 检查已有音频行。底模若只提供权重，外部 tokenizer 是唯一可用的 ID 映射依据。继承 legacy checkpoint 时仍须通过原始 ID 校验。

可在 `soulx_export.json` 的 `audio_vocabulary` 中核对底模行数 `rows_before`、继承的 `legacy_rows`、实际导出行数 `rows_after`、准备前输入 tokenizer（`families_before`）与底模（`backbone_families`）各自已知的音频 ID 范围和数量，以及所选词族的 `reused_tokens`、`added_tokens` 和 `id_range_after`。ID 范围为闭区间，非连续 ID 的逐码映射保存在 `config.json` 的 `soulx_layout.audio_token_ids`。例如，16,384 个音频 ID 已在 151,936 至 168,319 且其他所需 ID 均在表内时，168,320 行的底模会原样保留行数。

| WOASR_BACKEND | MODEL | 目标 |
| --- | --- | --- |
| glm（默认） | prepare 导出的五态 checkpoint | 仅可信状态位置，5 类 CE |
| duplex_pure_ce | 原始完整 HF state_llm，带原版 tokenizer 和完整 LM head | 原生词表 CE，监督可预测的 header 和可信非音频状态 |

`duplex_pure_ce` 的数据也通过 convert_data 转换，--model 指向原始 state_llm。首个 header 没有前驱，音频位置、未知状态和 batch padding 忽略。两条路径的 loss、token accuracy 分母及分类空间不同。继续原运行须使用其原始模型、目标和兼容的优化器/断点格式；五态导出只迁移权重。两条路径均支持 ms-swift full/DDP，Linux CUDA 环境固定 DeepSpeed 0.18.9。启动器面向本地模型，默认离线，固定 output_dir，正式运行应设置独立 OUTPUT_DIR。
