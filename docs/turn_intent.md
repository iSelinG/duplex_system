# 四态与话权头实验

从发声的第一块同时预测状态和话权。四态沿用 `idle=0, nonidle=1, complete=2, incomplete=3`。独立头输出一个 logit，经 sigmoid 得到话权概率。两者共享同一次 Qwen3 前向，使用同一个 block 第二个音频码的隐藏向量，仍为 160 ms 一块、40 ms 前瞻。没有额外 token、文本或第二次推理。

单声道只能给出「主动表达 / 附和」的弱标签。它没有记录 Agent 当时是否在播放，无法监督具体应当停播的时刻。模型可以认为用户在主动表达，同时判断用户还没说完。

## 复用旧标签

**保留五态源数据，尤其要保留 BC。** 在 [训练模板](../soulx_swift/plugin.py) 中，先从原序列派生话权目标，再把主任务和输入历史中的 BC 都映射为 N。提前把文件中的 BC 替换成 N 会丢掉负样本。原生 tokenizer 和五个原始状态 ID 都保留，模型实际只输出和回灌前四类。

下表用 N、C、I、B、_ 分别代表 nonidle、complete、incomplete、backchannel、idle。点号表示话权目标为 `-100`，该块仍可参与状态 CE。

| 原始序列 | 四态目标和历史 | 话权目标 | 原因 |
|---|---|---|---|
| `N N N C _` | `N N N C _` | `1 1 1 1 0` | 首块起为正，C 后的静音归零 |
| `N N I _ N C` | `N N I _ N C` | `1 1 1 1 1 1` | I 及其后的停顿保留话权 |
| `B B _ _` | `N N _ _` | `0 0 0 0` | 独立附和从首块起为负 |
| `B _` | `N _` | `0 0` | 极短 BC 也监督首块 |
| `B B N N C` | `N N N N C` | `. . 1 1 1` | 混合前缀不定性高，只用普通表达后缀 |
| `N N _` 或 `N N EOF` | N 保留 | 全部忽略 | 没有可信 C/I，无法确定意图 |

连续 N 必须紧跟可信 C 或 I，连续 B 必须紧跟可信 idle。开头静音、独立 BC 和 C 后的静音为 0。I 后的静音仍为 1，这是假设用户继续持有话权。遇到 `<|padding|>`、样本末尾或混杂的 N→B 时不跨界补标签。孤立 C/I 也不反推整句。终点用于离线构造监督，输入不携带未来意图。具体实现见 [intent_labels.py](../soulx_swift/intent_labels.py)。

新导出默认使用 `soulx_intent.version=2`。旧版 v1 checkpoint 继续按原规则跳过首块，WebSocket 从第二个连续 N 起逐块给候选。要训练 v2，请从原生五态模型重新运行下面的转换并重新训练，保留原标注，重建编码缓存。仅手改旧 checkpoint 的版本号无法学到首块判断。

## 训练

先用与 M0 相同的**训练前**五态原生模型、D0 划分、种子和训练预算进行对照。也可转换已训练的五态 checkpoint 做续训实验，需单列结果。转换只读取模型权重，不能直接恢复旧五态优化器。输出目录必须是新路径。

```bash
export BASE=/data/models/woasr-native
export MODEL=/data/models/woasr-intent-v2-init
python -m soulx_swift.prepare_intent --model "$BASE" --output "$MODEL" --intent-loss-weight 1
```

转换保留原 Qwen3、全部 embedding 行、音频 ID 和状态头前四行。独立话权头权重和偏置置零，初始概率 0.5。无需重新运行 projector。转换会清空旧五态损失和 BC 历史增强配置，四态训练会拒绝重新开启这些增强或五态加权项。

已有原五态 Swift `messages` 文件可直接训练。若只有 `text` 或 `sequence` 文件，按原方式转换一次，保留五态源序列和掩码。

```bash
python -m soulx_swift.convert_data --input /data/d0/train_raw.jsonl --output /data/d0/train.jsonl --model "$MODEL"
python -m soulx_swift.convert_data --input /data/d0/val_raw.jsonl --output /data/d0/val.jsonl --model "$MODEL"
```

如果只有打标端 `training_targets.jsonl`，可直接用下面的审计命令检查并省略 `--model`。正式训练还需对应的真实 GLM 码。在打标仓库沿用 `scripts/generate_glm_codes.py` 和 `scripts/pack_soulx_training.py`，已有匹配码时只需打包。无需重跑 Silero、ASR 或语义 API。

```bash
export TRAIN_DATA=/data/d0/train.jsonl VAL_DATA=/data/d0/val.jsonl
python -m soulx_swift.intent_labels --input "$TRAIN_DATA" --model "$MODEL" --examples 3 > train_intent_audit.json
python -m soulx_swift.intent_labels --input "$VAL_DATA" --model "$MODEL" --examples 3 > val_intent_audit.json
```

先检查正负样本数、`runs.backchannel`、`open_eof`、`ambiguous` 和 `samples_without_intent`。如果一类为零，检查原始 BC、切窗和掩码。没有话权目标的样本仍训练四态。不要复用上一次训练得到的五态编码缓存。

```bash
unset BC_PREFIX_NONIDLE_PROB BC_PREFIX_MAX_BLOCKS BC_BOUNDARY_EXTEND
unset SOULX_HISTORY_CONFIG SOULX_LOSS_CONFIG RESUME_FROM_CHECKPOINT
WOASR_BACKEND=glm_intent NPROC_PER_NODE=5 DEEPSPEED=zero2 \
  BATCH_SIZE=64 GRAD_ACC=2 MAX_STEPS=1370 LEARNING_RATE=2e-5 \
  MAX_LENGTH=2048 SAVE_STEPS=137 EVAL_STEPS=137 OUTPUT_DIR=ckpt/d0_intent_v2 \
  bash launch_swift.sh
```

这些参数对应每步 640 条的对照示例，实际按 M0 日志对齐。ms-swift 全参训练，两个头分别用普通 CE 和带掩码的 BCE。损失为 `(sum(CE) + λ × sum(BCE)) / 有效状态数`，λ 默认 1。有效状态数使用 Swift 跨进程和梯度累积的统一计数，两个任务都只因果移位一次。长表达按有效块贡献更多正样本。验证日志中 `eval_state_ce` 和 `eval_intent_bce` 分别按各自的监督块统计，另有 `eval_intent_coverage` 和 `eval_intent_positive_fraction`。总 loss 与五态 CE 不可直接比较。

## v2 话权和接话规则

WebSocket、EasyTurn 和验证集解码共用 [IntentGate](../soulx_swift/turns.py)。每个有效块都输出话权概率。一次取得话权后，I、停顿和分数回落都会保留话权。只有 C 可以发起接话确认。

| 当前情形 | 本块处理 | 下一块的模型历史 |
|---|---|---|
| 尚未取得话权，N 或 I 达到阈值 | 首次取得话权，发出一次停播候选 | N 或 I |
| 已经持有话权，出现 C | 无论当前话权分数高低都进入原确认窗 | C |
| 没有话权，C 自身达到阈值 | 本块首次取得话权，同时进入确认窗 | C |
| 没有话权，C 也没达到阈值 | 不发停播候选，不进入确认窗 | idle |
| idle 或预卷块 | 无法首次取得话权 | 按原状态解码 |

C 块仍标记持有话权。等待确认时不重复触发，连续 C 合并为一个候选。同轮撤销会恢复话权，下一次 C 可以重新进入确认窗。确认后释放，新轮次和会话重置时清空。若误取得话权后一直没有 C，话权会保留到重置。现有 Silero、hold、KV 回灌模式、计时和评分窗口保持不变。

**v2 只传一个阈值即可启用**。只传 `--barge-in-threshold` 或 `--accept-intent-threshold` 时，N、I、C 都使用这个值。两个都传时，N/I 首次取得话权用前者，尚未取得话权的 C 用后者。两个都省略可跑无门控对照。旧版只传 `--barge-in-threshold` 的命令现在也会改变 C 的放行和评分。v1 的 C 仍只检查当前块。

## 同一 checkpoint 验证两种推理

先在验证集看闭环状态和话权混淆。话权矩阵按真实行、预测列排列，0 为未持有话权，1 为持有话权。`onset_true_by_predicted` 单看首个 N 或独立 BC 的首块。`terminal_true_by_predicted` 只统计 C、I 和独立 BC 的首个 idle。长静音和长 N 段会主导整体准确率，建议把这两张表单独看。状态混淆矩阵使用上述话权规则。话权矩阵单独统计原始逐块概率，以接话阈值二值化，未配置时用 0.5。

```bash
export CHECKPOINT=ckpt/d0_intent_v2/checkpoint-1370
python -m soulx_swift.evaluate --model "$CHECKPOINT" --data "$VAL_DATA" \
  --device cuda --dtype bfloat16 --finalize-mode argmax --barge-in-threshold 0.8 \
  --output val_intent.json
```

EasyTurn 保留录音级 BC 负例。按同一清单、同一 Silero 起点和同一确认时钟重跑 M0、M1、M2。示例使用已提取显式轮次码和 Silero 标记的清单，窗口为 `[-150,+600] ms`，H240 从候选可用时刻起算。若原 M0 使用其他 hold 或起点，三组同步切换。

```bash
export M0=/data/models/checkpoint-1370
export GLM_MANIFEST=/data/easyturn/zh_glm.jsonl
common=(--data "$GLM_MANIFEST" --device cuda --dtype bfloat16 --bias 0
        --segment-mode silero-rounds --round-end explicit --cancel-while-voiced
        --finalize-mode argmax --hold-ms 240 --event-time confirmed
        --window-ms -150 600 --trace-blocks --draws 5000)
python -m soulx_swift.eval_easyturn "${common[@]}" --model "$M0" --output out_m0
common+=(--model "$CHECKPOINT" --baseline-outcomes out_m0/pred_b0_h240/outcomes.jsonl)
python -m soulx_swift.eval_easyturn "${common[@]}" --output out_m1
python -m soulx_swift.eval_easyturn "${common[@]}" --barge-in-threshold 0.8 --output out_m2
```

M1 关闭话权门控。M2 启用话权保持，0.8 只是示例值。每个阈值都要重新解码，优先比较相近接话率下 BC 和 incomplete 的 FI。不同 hold 可能因撤销恢复话权而改变后续状态，分配置的块指标见 `block_metrics_by_config`。

内置评分器在 `summary.json` 的 `diagnostics.<配置>.first_barge_in_by_label` 按录音标签统计首次触发时的状态。每条录音只计一次，`complete` 表示直到 C 才取得话权，`none` 表示从未取得。BC 上的首次停播候选和 FI 分开统计，即使候选被撤销也计入前者。FI 仍按最终确认的接话事件计算。

## WebSocket

四态使用 `--finalize-mode argmax`，保持 Silero 和 posthoc hold。关闭旧静音强制转移和超时自动接话，避免绕过话权判断。以 `ready.config` 为准。双阈值均默认关闭，下面的数值仅供联调。

```bash
python -m deploy.ws_vad_server --checkpoint "$CHECKPOINT" \
  --glm-tokenizer "$GLM_TOKENIZER" --silero-jit "$SILERO_JIT" \
  --finalize-mode argmax --hold-ms 240 \
  --barge-in-threshold 0.8
```

每个 `state` 消息携带四类 logits、`intent_prob`、`intent_suppressed` 和打断信号。配置消息可用 `accept_intent_threshold` 和 `barge_in_threshold`，两项都为 `null` 时关闭。两个阈值的实际取值见 `ready.config` 和 `config_ack.config`。

下面用同一个 0.8 阈值展示两轮输入，第一轮已确认后再开始短回答。

| 四态 | N | N | N | C | idle | N | C |
|---|---|---|---|---|---|---|---|
| 示例模型概率 | 0.61 | 0.85 | 0.47 | 0.21 | 0.08 | 0.43 | 0.96 |
| `barge_in_candidate` | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| `barge_in_active` | 0 | 1 | 1 | 1 | 0 | 0 | 1 |
| 开始确认 | 否 | 否 | 否 | 是 | 否 | 否 | 是 |

`barge_in_eligible` 表示当前块是否有资格首次取得话权。客户端仅在 TTS 正在播放且收到 `barge_in_candidate` 时考虑停播。回复请等 `turn_complete`，C 首次取得话权也无需额外等待一个模型块。

EasyTurn 的 `turn_trace.jsonl` 用 `barge_in_triggered` 和 `barge_in_active` 记录首次触发与保持状态。`first_barge_in_ms` 是首次触发块的实际可用时间，`first_barge_in_state` 记录该块的状态。用 `intent_prob` 和 `intent_suppressed` 核对低分 C 是否已获话权。
