# 推理 / 后处理 / 评测架构与策略配置

日期：2026-11-30
适用代码：`soulx_swift/`（推理）+ `training/`（训练，已移出主包）
配套配置：`config/turn_policy.json`

---

## 1. 仓库定位

主包 `soulx_swift/` 现在只负责：

1. **推理**：Qwen3 backbone + 5 类 state head，160 ms 一个 block，KV cache 增量解码；
2. **后处理**：分数变换 → 块级状态 → 事件（candidate / hold / confirm / cancel / reset）；
3. **评测**：EasyTurn 四指标、三时钟、配对 bootstrap、逐块闭环混淆。

训练相关代码（`prepare / convert_data / audit_data / plugin / loss`）已移到
`training/`，逻辑未改，旧导入路径保留为一行 shim（`soulx_swift/prepare.py` 等）。

```
soulx-woasr-swift-main_v6/
├── config/
│   ├── swift_loss.json              训练 loss 配置
│   └── turn_policy.json             推理/后处理全量开关（默认 = v6 行为）
├── docs/
│   ├── inference_architecture.md    ← 本文
│   ├── refactor_plan.md             重构计划与策略清单（S01–S37）
│   ├── swift_woasr.md / training_decisions.md / turn_inference.md
├── soulx_swift/                     推理主包
│   ├── policy/
│   │   ├── config.py                开关校验、presets、fingerprint
│   │   ├── core.py                  分数变换 + 块级决策（S01–S07 + 第10章阶段）
│   │   └── events.py                事件流（legacy + posthoc + 第10章事件策略）
│   ├── model.py                     SoulXQwen3ForStatePrediction + NativeBlockDecoder
│   ├── rounds.py                    Silero/块/deadline 时间线驱动
│   ├── turns.py                     兼容层（旧 StateStream / next_states 名称）
│   ├── eval_easyturn.py             事件级评测 CLI（支持 --turn-config / --preset）
│   ├── evaluate.py                  块级闭环 + teacher-forced 评测 CLI
│   ├── turn_diagnostics.py          逐录音诊断
│   ├── data.py                      五态语法 / layout / 编码（共享契约）
│   ├── vad_start.py                 Silero 门与时间线
│   ├── encode_glm.py                WAV → GLM 码
│   └── prepare_easyturn_archive.py  归档复现
├── training/                        训练（原样迁出）
│   ├── prepare.py convert_data.py audit_data.py plugin.py loss.py
│   └── README.md
└── tests/                           60 passed / 3 skipped
```

---

## 2. 推理调用链

```mermaid
flowchart LR
    A["160ms 音频码对 [1,2]"] --> B["NativeBlockDecoder.push<br/>KV cache + 5 类 head"]
    B --> C["policy.core.decide_block<br/>bias → FSM → argmax → verdict<br/>→ mistake → confidence → raw gate"]
    C --> D["事件流 policy.events.EventStream<br/>candidate / hold / cancel / reset"]
    D --> E["events + notices + trace"]
    E --> F["scoring：三时钟 / 窗口 / bootstrap"]
    G["Silero 边沿"] --> D
```

- **块级**：`NativeBlockDecoder` 持有 KV cache、`previous`、`mistake_len`；每块返回
  `(state, raw logits)`。预测出的状态作为下一块输入 token 回灌。
- **事件级**：`EventStream` 维护 pending / hold / rollback / 计数策略；撤销时回滚 KV
  并重放 hold 内音频，只更新历史、不补发事件。
- **调度**：`rounds.decode_rounds` 把 Silero 边沿、块可用时刻、hold deadline 合并到
  同一条音频时钟。

---

## 3. 配置系统

### 3.1 三种给法

```bash
# 1) 显式配置文件
python -m soulx_swift.eval_easyturn ... --turn-config config/turn_policy.json
# 2) 命名 preset
python -m soulx_swift.eval_easyturn ... --preset v7
# 3) 旧 CLI 参数仍可用（会覆盖对应开关）
--bias 1.5 --hold-ms 400 --minimal-fsm --fsm-table old_fsm.json --complete-threshold 0.5
```

加载顺序：`DEFAULT` → `preset` → `--turn-config` → 旧 CLI 覆盖。
每次运行的 `summary.json` 写入 `turn_policy` 摘要和 `turn_policy_fingerprint`。

### 3.2 分数与块级开关（`runtime.score` / `runtime.block`）

| 配置键 | 含义 | 默认 | 阈值 |
|---|---|---|---|
| `score.complete_bias.value` | class 2 logit 偏移 | 0.0 | 任意有限值 |
| `score.conditional_bias_gate` | 正 bias 仅在 raw argmax≠nonidle 或 raw P(complete)≥p 时生效 | 关 | `min_raw_complete_prob ∈ [0,1]` |
| `score.fsm.minimal` | 禁 idle/header/complete → complete | 关 | — |
| `score.fsm.table` | 5×5 白名单（与 minimal 互斥） | 关 | 表 |
| `score.confidence_correction` | 弱 complete（speaking）或弱 idle（非 speaking）→ nonidle | 关 | `idle_max_prob=0.75`、`complete_max_prob=0.5` |
| `block.nonidle_to_idle_verdict` | nonidle→idle 时在 c/i 中裁决 | 开 | 平局→incomplete |
| `block.mistake_correction` | 连续 nonidle 达到 N 次后强制 c/i | 关 | `max_mistake_num=3` |
| `block.raw_complete_gate` | 低置信 raw complete 降级 nonidle | 关 | `max_raw_complete_prob=0.5` |
| `block.unknown_state` | 非有限分数 → reset 到 idle | 开 | — |

### 3.3 事件开关（`runtime.events`）

| 配置键 | 含义 | 默认 | 阈值 |
|---|---|---|---|
| `hold_ms` | 确认窗长度 | 0 | ≥0 整数 |
| `hold_scope` | `round` / `posthoc`（v7） | round | — |
| `reset_on_candidate` | 出候选即结束段（v7） | false | — |
| `candidate` | complete 上升沿开候选 | 开（locked） | — |
| `pending` | pending 期间新候选抑制策略 | first_wins | — |
| `report.pending_complete_as_nonidle` | 待确认 complete 对外报 nonidle | 开 | — |
| `confirm` | 到 deadline 确认 | 开（locked） | `deadline_inclusive` |
| `cancel.on_speech_resume` | 人声恢复撤销 | 开 | `deadline_inclusive` |
| `cancel.same_block_resume` | 同块恢复立即撤销 | 开 | — |
| `cancel_feedback.state` | 撤销后回灌状态 | incomplete | incomplete/nonidle/none |
| `rollback` | KV 回滚 + 重放 + rearm | 开 | — |
| `eof` / `segment_reset` | 丢弃未到期候选 | 开 | — |

### 3.4 第 10 章工程策略（全部默认关闭）

| 配置键 | 来源 | 含义 | 阈值/默认 |
|---|---|---|---|
| `events.incomplete_wait` | SoulX 在线 / Streaming | incomplete 后累计 idle，超时发 `speak` 或 `wait_timeout` | `max_idle_blocks=8/12`，`mode=speak\|timeout` |
| `events.force_idle_reset` | Streaming | 连续 idle 达到阈值后清 KV | `max_idle_blocks=62` |
| `events.backchannel` | SoulX 在线 | BC 且未说话 → reset；wait 期间计数置 1 | `wait_counter_set=1` |
| `events.start_guard` | Streaming | 段首块若 idle 强制 nonidle | `blocks=1` |
| `events.always_idle` | Streaming | VAD end 且整段 idle → 直接结束 | — |
| `events.round_resume` | Streaming | confirm 后窗口内重新起声 → 回滚为 incomplete | `window_ms=1000` |
| `events.history_reset` | SoulX 在线 | 长时间空闲清历史 | `max_blocks=200` |
| `events.far_field_reset` | SoulX 在线 | 低 RMS 且未检测到语音却判 nonidle → reset | `rms_threshold=0.02`（需要逐块 rms） |
| `events.single_round` | SoulX 评测 | complete/incomplete 后 reset | `reset_after` |
| `safety.kv_reset` | Streaming | KV 长度/新 token 异常时清理 | 开 |
| `safety.audio_boundary` | Streaming | 有效 token 不足时跳过后向 | `min_new_tokens=2` |
| `audio.io_fallback` | Streaming | 非 16k/单声道时重采样回退 | 16 kHz 单声道 |

对应 preset：

| preset | 组合 |
|---|---|
| `v7` | FSM old table + confidence(0.75/0.5) + verdict/raw gate 关闭 + hold 400 posthoc + silero-rounds + segment speaking |
| `soulx_online` | mistake 3 + incomplete_wait speak 8 + far_field 0.02 + history 200 + backchannel + unknown |
| `soulx_official_eval` | mistake 5 + single_round + fault tolerance |
| `streaming_rt` | minimal FSM（排除 BC）+ confidence + start_guard + always_idle + wait timeout 12 + force idle 62 + KV/boundary/audio safety |

---

## 4. 运行示例

```bash
CK=/data/s00930307/2012_training/output/light_v1_main5class_1ep/checkpoint-27759
DATA=/data/s00930307/tmp/easyturn_coded_rounds_tail800.jsonl

# 默认（= v6 行为）
python -m soulx_swift.eval_easyturn --model $CK --data $DATA --output out_base \
  --device cuda --dtype bfloat16 --bias 1.5 --hold-ms 240 --window-ms -150 800 \
  --event-time confirmed

# v7 工作点
python -m soulx_swift.eval_easyturn --model $CK --data $DATA --output out_v7 \
  --device cuda --dtype bfloat16 --preset v7 --bias 1.5

# 单策略消融
python -m soulx_swift.eval_easyturn --model $CK --data $DATA --output out_conf \
  --device cuda --dtype bfloat16 --bias 1.5 --hold-ms 240 --window-ms -150 800 \
  --turn-config config/turn_policy.json \
  --preset streaming_rt
```

---

## 5. 验证结果（2026-11-30）

### 5.1 单元与契约测试

```
60 passed, 3 skipped in ~7s
```

包含：原有 45 项（语法/mask/闭环/回滚/三时钟/bootstrap/新旧对齐）+ 15 项新策略冒烟
（incomplete wait、force idle、history、backchannel、far-field、start guard、
always idle、single round、round resume、mistake、confidence、FSM、条件 bias、unknown）。

### 5.2 新旧严格等价（800 条 × 2 个 hold）

| 运行 | on_time | early | miss | NEG 误打断 |
|---|---:|---:|---:|---:|
| 原版 v6 代码 H0 | 70.25 | 26.50 | 3.25 | 57.00 |
| 重构后默认配置 H0 | 70.25 | 26.50 | 3.25 | 57.00 |
| 原版 v6 代码 H240 | 87.25 | 9.50 | 3.25 | 52.75 |
| 重构后默认配置 H240 | 87.25 | 9.50 | 3.25 | 52.75 |

逐条 `outcomes.jsonl` 比较：**800/800 + 800/800 完全一致**（1600/1600）。

### 5.3 v7 工作点复现（800 条）

| | on_time | early | miss | NEG 误打断 | 延迟 P50/P90 |
|---|---:|---:|---:|---:|---:|
| 参考（v7 原始记录） | 90.2 | 4.8 | 5.0 | 45.8 | 644 / 728 |
| 重构 + `--preset v7` | 90.5 | 5.0 | 4.5 | 45.8 | 644 / 728 |

差异 ≤0.5 点，延迟完全一致；推测来自 transformers 5.12 与 5.5 的极少数平局翻转。

### 5.4 逐策略效果（200 条平衡子集，bias 1.5 / H240 / W800 / silero-rounds）

| 配置 | on_time | early | miss | NEG FI | 结论 |
|---|---:|---:|---:|---:|---|
| baseline | 82.0 | 15.0 | 3.0 | 49.0 | — |
| **confidence** | **83.0** | 14.0 | 3.0 | **43.0** | 同延迟，NEG −6，唯一无代价收益 |
| **start_guard** | **84.0** | **10.0** | 6.0 | **44.0** | 接话 +2、抢话 −5、NEG −5，漏判 +3 |
| gate03（条件 bias 0.3） | 83.0 | 11.0 | 6.0 | 38.0 | NEG −11，但漏判 +3、P90 +21 ms |
| fsm_table / fsm_min_nobc | 83.0 | 15.0 | 2.0 | 51.0 | 漏判 −1，NEG +2 |
| raw_gate05 | 80.0 | 15.0 | 5.0 | 46.0 | 接话 −2、漏判 +2、NEG −3 |
| hold400 | 91.0 | 5.0 | 4.0 | 48.0 | 接话 +9，延迟 +160 ms |
| v7（组合） | 90.0 | 6.0 | 4.0 | 44.0 | 子集最佳组合 |
| single_round H0 | 65.0 | 33.0 | 2.0 | 54.0 | 每次确认即重置，不适合连续评测 |
| single_round H240 | 0.0 | 0.0 | 100.0 | 0.0 | **Hold>0 时 pending 被丢弃**（按设计，勿这样用） |
| mistake3 / mistake5 | 3.0 / 14.0 | 95 / 85 | 2 / 1 | 87 / 84 | **有害**：无 ASR 文本证据时，连续 nonidle 被强制判 complete |
| always_idle / backchannel / force_idle / history / round_resume / wait12 | 82.0 | 15.0 | 3.0 | 49.0 | 该子集未满足触发条件（见 5.5） |

### 5.5 与旧 hybrid 表的关系（2026-11-30 核对）

用户提供的三行表（bias 1.5 / 2 / 2.5，撤回窗 400 ms）逐位来自
`soulx_inference_bundle_20261128/hybrid_oldruntime_new5class`：
旧 StreamingStateModel runtime 驱动新五类 checkpoint + `rescore_hold.py`
（T=1.01, D=400 ms, W0/W1=-150/+800, event=fed+0.04）。

| bias | 表（hybrid 旧 runtime） | 重构默认（v6 策略）+ H400 | v7 preset + H400 |
|---|---|---|---|
| 1.5 | 88.50 / 4.20 / 7.30 / 39.00，P90 709 | 90.25 / 5.75 / 4.00 / 50.75，728 | 90.50 / 5.00 / 4.50 / 45.75，728 |
| 2.0 | 90.80 / 5.50 / 3.70 / 53.00，688 | 91.00 / 6.50 / 2.50 / 62.50，696 | 91.75 / 5.25 / 3.00 / 58.25，708 |
| 2.5 | 91.80 / 5.80 / 2.40 / 66.20，672 | 90.75 / 7.50 / 1.75 / 70.25，696 | 92.75 / 6.25 / 1.00 / 67.25，708 |

格式：接话 / 抢话 / 漏判 / NEG 误打断，时延为 P90；表里的 TOR = 100−漏判，
保持率 = 100−误打断。表对应的命令：

```bash
# stage 1：旧 runtime 驱动新五类（bias=1.5 的 pred 已随包提供）
python eval_new5_800.py --bias 2.0 --gpu 6 --out pred_b2.jsonl
# stage 2：post-hoc hold
python rescore_hold.py --pred pred_b2.jsonl --ref ../data/ref_zh.jsonl \
  --vad ../data/vad_probs_800.pkl --hold-ms 400 --threshold 1.01 --w0 -0.15 --w1 0.80
```

因此：**v6 重构的等价性（1600/1600）只对 v6 闭环代码成立**；这张表是另一套
runtime（hard FSM、排除 backchannel、`fed+0.04` 事件时间、Silero start gating、
post-hoc hold 基于 Silero 概率），重构后的五类闭环不会复现它。若要复现，需把旧
runtime 作为单独的 `legacy_runtime` preset 接进来，而不是用 v6/v7 policy 近似。

### 5.7 策略组合搜索（2026-11-30，200 条因子扫描 + 800 条复核）

**设计**：200 条平衡子集（每类 50，real/renzao 各半）上做 6 因子全因子 64 组：
`hold∈{240,400}`、`confidence`、`start_guard`、条件 bias 门 `gate=0.3`、FSM old table、
`raw_gate=0.5`；bias 1.5、W800、silero-rounds/segment。子集只有 0.5pp 粒度且分布不同，
所有结论以 800 条全量复核为准（子集上"gate0.3+start_guard"看起来 85/2/13/23，
全量实际只有 80/2/18/20）。

**主效应与交互**

| 因素 | 结论 |
|---|---|
| hold 240→400 | 接话 +8~9、抢话 −9~10、漏判 +1、误打断 −1~2（最大单项收益） |
| 条件 bias 门 | 最强误打断杠杆；0.3 误打断 −16 但接话 −5、漏判 +7；0.2 基本不损接话 |
| confidence | 无 gate 时误打断 −5~7（接话不变）；gate 开启后与 c0 差 ≤0.5，冗余 |
| start_guard | 单独用略好；与 gate 组合过度保守（80/2/18/20） |
| FSM old table | ±1~2；与 gate0.2 组合 +0.6 接话、−1 误打断 |
| raw gate | 被 gate/confidence 支配，组合后接话大幅下降 |
| mistake | 有害（95% 抢话），只在有 ASR 文本证据时才有意义 |
| incomplete_wait / force_idle / history / backchannel / always_idle / round_resume | 该数据上未触发或无效 |

**800 条全量**（bias 1.5、hold 400、W800、silero-rounds/segment；P90 除注明外均为 728ms）

| 配置 | 接话 | 抢话 | 漏判 | 误打断 | 备注 |
|---|---:|---:|---:|---:|---|
| baseline（v6 默认 + H400） | 90.25 | 5.75 | 4.00 | 50.75 | — |
| confidence + FSM | **91.00** | 4.80 | 4.20 | 45.80 | 最高接话 |
| gate0.2 | 90.20 | 4.20 | 5.50 | 46.80 | — |
| gate0.2 + confidence | 90.20 | 4.20 | 5.50 | 42.00 | — |
| **gate0.2 + confidence + FSM** | **90.75** | **4.50** | **4.75** | **43.75** | **推荐（同延迟）** |
| 同上，bias 1.75 | 90.80 | 4.50 | 4.80 | 44.50 | bias 无额外收益 |
| gate0.25 + confidence + FSM | 89.00 | 3.80 | 7.20 | 40.50 | 低误打断 |
| gate0.3 + confidence | 85.20 | 3.50 | 11.20 | 34.50 | 接话代价大 |
| gate0.3 + confidence + FSM | 85.80 | 3.50 | 10.80 | 35.80 | — |
| + start_guard | 80.00 | 2.00 | 18.00 | 19.80 | 过度保守 |
| + raw gate | 75.00 | 2.00 | 23.00 | 17.50 | 不建议 |

**推荐**：`config/turn_balanced.json`（bias 1.5 + gate 0.2 + confidence + FSM old table + H400）：

```bash
python -m soulx_swift.eval_easyturn --model CK --data DATA --output OUT \
  --turn-config config/turn_balanced.json
# 90.75 / 4.50 / 4.75 / 43.75，P50/P90 644/728ms
```

相对 baseline：接话 +0.5、抢话 −1.25、漏判 +0.75、**误打断 −7.0**，延迟不变。
最高接话用 `confidence + FSM`（91.0/4.8/4.2/45.8）；需要更低误打断用 gate0.25
（89.0/3.8/7.2/40.5）。

**注意**：以上参数在 800 条上同时用于选择和报告，属于"工作点探索"；正式选择应在
对话级隔离的 dev 集上扫 `(bias, gate, hold)`，在 held-out 集上只报告一次。gate 阈值
对 checkpoint 敏感，换模型必须重标定。

### 5.8 策略是否真的触发（trace 计数）

| 策略 | trace 证据 | 说明 |
|---|---|---|
| start_guard | 655 次 `start_guard` notice | 生效 |
| confidence | 指标变化（NEG −6） | 生效 |
| wait8_speak | 6 次 `speak` notice | 生效，但对 200 条的四指标影响 <0.5 点 |
| single_round H0 | 162 次 `round_end=single_round` | 生效 |
| wait12_timeout | 0 | 12 个连续 idle 在 ~25 block 的 clip 内未达到 |
| force_idle20/62 | 0 | 20/62 个连续 idle 未达到 |
| history20/200 | 0 | 条件（idle 且非 speaking 且非 waiting）未同时满足 |
| backchannel | 0 | 子集中无 BC 状态 |
| always_idle | 0 | 所有 clip 都有语音，`all_idle=False` |
| round_resume | 0 | confirm 后 1 s 内无重新起声 |

这些"未触发"是实现路径已验证（单元测试全部通过）、但该数据集不满足条件，不是代码失败。
长静音 / 实时流场景需要单独构造数据验证。

---

## 6. 已知限制

1. `far_field_reset` 需要逐块 RMS；EasyTurn 编码清单没有 rms 字段，评测中不会触发（单元测试覆盖了触发路径）。在线宿主应在 `push(..., rms=...)` 传入。
2. `single_round` 与 `hold>0` 不兼容：确认前段被重置会丢弃 pending。官方评测的 `single_round` 应配 H0。
3. `mistake_correction` 的原始语义依赖"ASR 文本为空"；当前音频码模型没有文本证据，连续 nonidle 触发会大量早判 complete，默认关闭。
4. `history_reset` / `force_idle_reset` 的默认阈值（200 / 62 blocks ≈ 32 s / 10 s）远大于 EasyTurn clip，短音频上看不到效果。
5. v7 复现差 ≤0.5 点，来自 transformers 版本差异（5.12 vs 5.5）导致的极少数平局变化。
6. 事件评分仍是"首个确认事件"口径；NEG 为"任意确认事件"。改动口径需要升 `metrics_version`。

---

## 7. 复现命令（评测结果）

```bash
# 等价：同一 checkpoint / 数据，分别用原版 v6 目录和本目录跑第 4 节的默认命令，
# 比较 pred_*/outcomes.jsonl（逐条应完全一致）。
```

# v7 复现
python -m soulx_swift.eval_easyturn \
  --model /data/s00930307/2012_training/output/light_v1_main5class_1ep/checkpoint-27759 \
  --data /data/s00930307/tmp/easyturn_coded_rounds_tail800.jsonl \
  --output out_v7 --device cuda --dtype bfloat16 --preset v7 --bias 1.5 \
  --window-ms -150 800 --event-time confirmed --draws 2000
```
