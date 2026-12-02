# woASR v6 后处理模块化重构方案（评审版）

- 日期：2026-11-28
- 范围：`soulx_swift/` 推理后处理（块级决策 + 事件层 + 分段调度）与评测计分
- 状态：**已实施（2026-11-30）**。默认行为与原版逐条一致（800×2 hold，1600/1600）；
  新策略见 `docs/inference_architecture.md`，开关见 `config/turn_policy.json`。
- 原设计稿目标：把现有后处理策略全部显式化、可开关、阈值集中；在不改变默认行为的前提下拆成模块；为后续"状态优化策略"提供插入点。

---

## 1. 复测基线

```bash
cd /data/s00930307/2012_training/soulx-woasr-swift-main_v6
/root/miniconda3/envs/s2tt-tts/bin/python -m pytest tests -q -rs -p no:cacheprovider
# 45 passed, 3 skipped in 9.3s
```

| 项 | 结果 |
|---|---|
| 通过 | 45 |
| 跳过 | `tests/test_swift_integration.py:25` ×2（`RUN_SWIFT_INTEGRATION` 未开，属 opt-in） |
| 跳过 | `tests/test_swift_woasr.py:252` ×1（环境无 `peft`） |
| 环境 | Python 3.10、torch 2.7.0、transformers 5.12.1、safetensors 0.8.0 |
| 未覆盖 | 环境没有 `ms-swift`，训练侧集成测试未运行；仓库 pin 的是 transformers 5.5.0，本环境 5.12.1 下 45 项仍通过 |

**重构验收线：以上 45 项必须保持通过；opt-in 集成路径不得改动接口。**

---

## 1.5 编号约定：S01–S37 是什么

**S = Strategy。S01–S37 是本方案给"现有"后处理规则编的序号**，只用于"文档 ↔ 配置 ↔ 代码"三方对照。代码里没有这些名字，它们不是类名、函数名或开关名；实施后会变成 `policy/` 下的类名（例如 S07 → `RawCompleteGate`）。

| 编号区间 | 分组 | 数量 | 对应配置前缀 | 一句话 |
|---|---|---|---|---|
| S01–S04 | 分数变换 | 4 | `runtime.score.*` | 在 argmax 之前改 logits |
| S05–S07 | 块级决策 | 3 | `runtime.block.*` | 把 5 个分数变成 1 个状态 |
| S08–S18 | 事件层 | 11 | `runtime.events.*` | 候选、hold、确认、撤销、回滚 |
| S19–S26 | 分段与调度 | 8 | `runtime.segment.*` | Silero 起段、轮次、warmup |
| S27–S37 | 评测计分 | 11 | `scoring.*` | 三时钟、窗口、bootstrap |

读法示例：**S07 = raw complete 门 = `runtime.block.raw_complete_gate` = `turns.py:91-99`**。
"改历史"一列：该策略是否改变回灌给模型的下一块状态。改 = 换参数必须重新解码；不改 = 可以复用一次解码只重算指标。

---

## 2. 现有后处理策略全量清单

"改历史"= 该策略会影响回灌给模型的下一块状态，因此换配置必须重新解码；否则可以复用一次解码做离线重打分。

### 2.1 分数变换（`turns.py:12-57`）

| ID | 策略 | 语义 | 阈值 / 参数 | 默认 | 位置 | 配置键 | 改历史 |
|---|---|---|---|---|---|---|---|
| S01 | complete_bias | `logits[2] += b` | `b` 有限值 | `0.0` | `turns.py:12-23` | `runtime.score.complete_bias` | 是 |
| S02 | 条件 bias 门 | 仅当 `b>0` 且（raw argmax≠nonidle 或 raw P(complete)≥p）才加 `b` | `p∈[0,1]` | 关（`0`） | `turns.py:20-24` | `runtime.score.conditional_bias_gate` | 是 |
| S03 | minimal FSM | `prev∈{header(-1), idle, complete}` 时禁用 complete | — | 关 | `turns.py:52-57` | `runtime.score.fsm.minimal` | 是 |
| S04 | FSM 白名单 | 5×5 允许转移表，非法目标 `-inf` | 表 | 关 | `turns.py:29-43,50-51` | `runtime.score.fsm.table` | 是 |

### 2.2 块级决策（`turns.py:60-100`）

| ID | 策略 | 语义 | 阈值 / 参数 | 默认 | 位置 | 配置键 | 改历史 |
|---|---|---|---|---|---|---|---|
| S05 | 5 类 argmax | 变换后取最大 | — | 常开 | `turns.py:80` | `runtime.block.argmax`（locked） | 是 |
| S06 | nonidle→idle 裁决 | `prev==nonidle && argmax==idle` → complete 当且仅当 `s[c] > s[i]`（平局→incomplete）；FSM 时要求至少一个候选有限 | 平局方向 | 常开 | `turns.py:81-90` | `runtime.block.nonidle_to_idle_verdict`（locked） | 是 |
| S07 | raw complete 门 | raw argmax=complete 且 raw P(complete)≤t 且 speaking 且结果为 complete → nonidle | `t∈[0,1]` | 关（None） | `turns.py:91-99` | `runtime.block.raw_complete_gate` | 是 |

### 2.3 事件层（`turns.py:103-326`）

| ID | 策略 | 语义 | 阈值 / 参数 | 默认 | 位置 | 配置键 | 改历史 |
|---|---|---|---|---|---|---|---|
| S08 | hold 确认窗 | `deadline = candidate.available_ms + h`；`now ≥ deadline` 确认 | `h ≥ 0` 整数 | `0` | `turns.py:205-235` | `runtime.events.hold_ms` | 否 |
| S09 | pending 先到先得 | 已有候选时新上升沿记 `suppress`，保留首个 | — | 开 | `turns.py:299-302` | `runtime.events.pending` | 否 |
| S10 | 待确认上报 nonidle | 未确认的 complete 对外报 nonidle；确认后透传；遇非 complete 重置 | — | 开 | `turns.py:289-291,313-315` | `runtime.events.report` | 否 |
| S11 | 人声恢复撤销 | `speech_resumed && now ≤ deadline` → cancel（同时刻撤销优先） | `deadline_inclusive` | 开 | `turns.py:225-227` | `runtime.events.cancel.on_speech_resume` | 触发回滚 |
| S12 | 同块恢复立即撤销 | 候选块 `available_ms == last_resume_ms` → 立即撤销 | — | 开 | `turns.py:307-310` | `runtime.events.cancel.same_block_resume` | 触发回滚 |
| S13 | 撤销反馈类别 | 撤销后回灌 `incomplete`/`nonidle`/`none` | 三选一 | `incomplete` | `turns.py:128-139,182-192` | `runtime.events.cancel_feedback` | 是 |
| S14 | KV 回滚 + 重放 | 回到候选块末 KV；重放 hold 内音频；滑窗 cache 用快照 | — | 开 | `model.py:145-159`、`turns.py:182-203` | `runtime.events.rollback` | 是 |
| S15 | 撤销后 rearm | 事件流 `previous` 重置为反馈状态，允许重新开窗 | — | 开 | `turns.py:190-192` | `runtime.events.rollback.rearm_previous_to_feedback` | 否（影响候选检测） |
| S16 | EOF 丢弃候选 | 未到期候选 `drop(reason=eof)` | — | 开 | `turns.py:318-326` | `runtime.events.eof` | — |
| S17 | 段重置丢弃候选 | `start_segment` 时 `drop(reason=segment_reset)` | — | 开 | `turns.py:155-157` | `runtime.events.segment_reset` | — |
| S18 | 事件块内偏移 | `event_ms = start + block_index×160 + 40` | `40 ms` | 40 | `turns.py:283` | `contract.event_offset_within_block_ms` | 否 |

### 2.4 分段 / 调度（`rounds.py`、`vad_start.py`）

| ID | 策略 | 语义 | 阈值 / 参数 | 默认 | 位置 | 配置键 | 改历史 |
|---|---|---|---|---|---|---|---|
| S19 | warmup 预卷块 | 结束于首个人声帧前 `margin` 的块只预热、不出候选（仍进 KV） | `margin=32 ms` | 开 | `rounds.py:109-114` | `runtime.segment.warmup` | 是（进 KV） |
| S20 | 预卷 speaking 重算 | 预卷块用其原始截止时刻的 Silero 标志 | — | 开（非 continuous） | `rounds.py:118-124` | `runtime.segment.preroll_speaking_recompute` | 是（影响 S07） |
| S21 | 分段模式 | continuous / silero-start / silero-rounds | 三选一 | `continuous` | `rounds.py:80-133` | `runtime.segment.mode` | 是（重置 KV） |
| S22 | round 结束规则 | `silero`：观察到 ≥500 ms 静音的首个完整帧末端；`explicit`：等宿主 | 二选一 | `silero` | `rounds.py:103`、`vad_start.py:94-107`、`encode_glm.py:186-198` | `runtime.segment.round_end` | 是（提码与解码窗口） |
| S23 | 确认后重置 | silero-rounds 下确认即结束段并清 KV | — | auto | `turns.py:231-233`、`rounds.py:55` | `runtime.segment.reset_on_confirm` | 是 |
| S24 | speaking 来源 | `vad`：最后一个完整 Silero 帧；`segment`：段是否激活 | 二选一 | `vad` | `turns.py:255-257` | `runtime.segment.speaking_source` | 是（影响 S07/S06） |
| S25 | VAD 起段门 | `p ≥ 0.5` 且距上次人声 ≥500 ms；预卷 500 ms | `0.5 / 500 / 500` | 同左 | `vad_start.py:10-60` | `runtime.segment.vad` | 决定段起点 |
| S26 | Silero 端点 | 严格 `p > 0.5` 的最后一帧末端（含补零末帧） | `0.5` | 0.5 | `vad_start.py:75` | `runtime.segment.vad.endpoint_threshold` | 评测参考点 |

### 2.5 评测计分（`eval_easyturn.py`、`evaluate.py`）

| ID | 策略 | 语义 | 阈值 / 参数 | 默认 | 位置 | 配置键 | 改历史 |
|---|---|---|---|---|---|---|---|
| S27 | 三时钟 | event / deadline / confirmed，主表二选一 | 三选一 | `confirmed` | `eval_easyturn.py:668-686` | `scoring.clock` | 否 |
| S28 | 评分窗口 | 首个事件相对 `speech_end_ms` 的闭区间 | `[-150, +600] ms` | 同左 | `eval_easyturn.py:283,570` | `scoring.window_ms` | 否 |
| S29 | POS/NEG 规则 | POS 取首个确认事件；NEG 任意确认事件 | — | 固定 | `eval_easyturn.py:293-322` | `scoring.pos_rule/neg_rule` | 否 |
| S30 | event 时钟校准 | 仅 event 时钟加偏移；禁止与自定义 scorer 同用 | 有限值 | `0` | `eval_easyturn.py:558-562,674` | `scoring.event_offset_ms` | 否 |
| S31 | +160 ms 诊断 | 事件位置统一 +160 看结局翻转 | `160 ms` | 开 | `eval_easyturn.py:680-685` | `scoring.plus_160ms_diagnostic` | 否 |
| S32 | 配对 bootstrap | POS/NEG 分层、逐 ID 配对、全配置共享抽样 | `draws/seed` | `2000/42` | `eval_easyturn.py:342-393` | `scoring.bootstrap` | 否 |
| S33 | 基线 outcomes | 逐 ID 配对基线 | 路径 | 无 | `eval_easyturn.py:437-469,571-584` | `io.baseline_outcomes` | 否 |
| S34 | 自定义 scorer | `score(row, events) -> (pred, outcome)` | 路径 | 无 | `eval_easyturn.py:335-340,563-569` | `io.scorer` | 否 |
| S35 | 逐块混淆 | 需 `state_label_ids`（可选 `block_loss_mask`） | 连续模式 | 开 | `eval_easyturn.py:396-412,636-637` | `scoring.block_confusion` | 否 |
| S36 | 对齐开关集合 | 任一开启即要求 Silero marks | — | 关 | `eval_easyturn.py:495-509` | 由 S03/S04/S07/S21 推导 | 否 |
| S37 | evaluate 闭环 | 逐块闭环 + teacher-forced；事件容差、截断长度 | `±2 块`、`2048` | 同左 | `evaluate.py:56-75,103-121` | `runtime.score` + `scoring.evaluate_cli` | 是 |

### 2.6 非策略（校验 / 安全，不进策略清单）

- `hold>0` 时每条录音必须提供 `speech_resumed_ms` 或 `silero_marks`（`eval_easyturn.py:552-556`）。
- `--event-offset-ms` 与 `--scorer` 互斥；`--scorer` 与 `--window-ms` 互斥。
- `nonidle_min_complete_prob` 只在原生 decoder 下生效（`eval_easyturn.py:585-590`）。
- 位置容量 `3*(n+1)+1 ≤ max_position_embeddings`（`rounds.py:115-116`）、时钟单调（`turns.py:217`）、状态索引范围（`turns.py:281-282`）。
- 数据侧：`GrabObserved` 时长与块数一致（`eval_easyturn.py:113-117`）、码本 sha 一致（`eval_easyturn.py:90-99`）。

---

## 3. 配置文件

路径：`config/turn_policy.json`（已创建，schema_version=1）。

约定：

- 每个策略有 `enabled`；语法不变量有 `locked: true`，校验器拒绝关闭 S05/S06/S08-confirm/候选检测。
- 阈值全部显式写在文件里（bias、hold、窗口、bootstrap、VAD、warmup margin、event 偏移）。
- **v1 流水线顺序固定**：`complete_bias → conditional_gate → fsm → argmax → verdict → raw_gate`，配置只能开关，不能重排（重排会改变语义，留到 v2 显式 `order` 字段）。
- `runtime` 段描述在线行为；`scoring` 段描述离线计分；`io` 段只是路径与设备；`reserved_for_future` 是已规划但未实现的开关，全部 `enabled=false, implemented=false`。
- 任何"会改变回灌历史"的开关（S01–S07、S13、S14、S19–S24）都会让扫参时每个配置必须重新解码；其余可以复用 trace。

校验规则（Phase 1 实现）：

1. 未知键报错；`_` 前缀忽略。
2. `states` 必须等于 `data.STATES`；`block_ms/codes_per_block/code_ms` 必须与 layout 一致。
3. `complete_bias.value` 有限；`min_raw_complete_prob ∈ [0,1]`；`max_raw_complete_prob ∈ [0,1]`。
4. `minimal` 与 `table` 互斥（同开报错）。
5. `hold_ms` 非负整数；`warmup.margin_ms ≥ 0`。
6. `cancel_feedback.state ∈ allowed`；`none` 要求 `rollback.enabled=false`。
7. `mode`/`round_end`/`speaking_source` 在各自 `allowed_*` 内。
8. `reset_on_confirm ∈ {auto,true,false}`；`auto` 解析为 `mode == silero_rounds`。
9. `window_ms[0] ≤ window_ms[1]`；时钟在 `allowed_clocks` 内。
10. `bootstrap.draws ≥ 1`、`ci_percentiles` 单调且在 `(0,100)`。
11. `locked` 策略不得 `enabled=false`。
12. 计算 `fingerprint = sha256(规范化 JSON)`，写入每次运行的 `summary.json`。

开关示例：

```bash
# 关掉 raw 门，打开 minimal FSM，切 silero-rounds + H240
python -m soulx_swift.eval_easyturn --model CKPT --data M.jsonl \
  --turn-config config/turn_policy.json \
  --set runtime.block.raw_complete_gate.enabled=false \
  --set runtime.score.fsm.minimal.enabled=true \
  --set runtime.segment.mode=silero_rounds \
  --set runtime.events.hold_ms=240 \
  --output sweep_fsm
```

---

## 3.5 文件结构：现状 → 目标

### 3.5.1 现状（实际文件，行数为实测）

```
soulx-woasr-swift-main_v6/
├── README.md / NOTICE / LICENSE / SOURCE_MANIFEST.json / VALIDATION.json
├── launch_swift.sh                  swift sft 封装（全参、ZeRO-2、bf16）
├── requirements-swift.txt           ms-swift 4.3.0 / transformers 5.5.0
├── config/
│   ├── swift_loss.json              五类 CE 默认配置
│   └── turn_policy.json             ★ 本次新增：后处理策略开关（尚未被代码读取）
├── docs/
│   ├── swift_woasr.md               训练/导出/使用
│   ├── training_decisions.md        为什么先修监督再改 loss
│   ├── turn_inference.md            160ms 闭环、hold、三时钟、归档
│   └── refactor_plan.md             ★ 本次新增：本方案
├── soulx_swift/                     （18 个模块，约 3.7k 行）
│   ├── data.py                180   语法 / layout / 编码
│   ├── prepare.py             413   扩表 + 烘焙 + 旧 checkpoint 迁移
│   ├── convert_data.py        156   原始数据 → Swift messages
│   ├── audit_data.py          107   频次 / 泄漏审计
│   ├── plugin.py              112   ms-swift 注册（model/template/loss）
│   ├── loss.py                 92   五类 CE + 消融项
│   ├── model.py               183   forward + NativeBlockDecoder
│   ├── turns.py               379   next_states + StateStream + replay   ← 后处理核心
│   ├── rounds.py              138   Silero/块/deadline 调度              ← 后处理核心
│   ├── vad_start.py           107   SileroStartGate + timeline + round_windows
│   ├── turn_diagnostics.py    244   诊断（重算一遍决策）                 ← 重复逻辑
│   ├── evaluate.py            182   逐块闭环 + teacher-forced
│   ├── eval_easyturn.py       901   扫参/三时钟/bootstrap/摘要           ← 重复逻辑
│   ├── encode_glm.py          284   WAV → GLM 码
│   └── prepare_easyturn_archive.py 246  归档复现
└── tests/                     约 1.6k 行，7 个文件（45 passed / 3 skipped）
```

### 3.5.2 目标（新增 6 个文件 + 修改 4 个，其余不动）

```
soulx_swift/
├── policy/                     ★ 新增：纯后处理，不 import torch 模型
│   ├── schema.py               配置加载、校验、fingerprint、describe
│   ├── registry.py             enabled/locked/mutex 强制 + 构建流水线
│   ├── transforms.py           S01–S04
│   ├── block.py                S05–S07
│   ├── events.py               S08–S17（返回 Intent，不碰 KV）
│   └── segment.py              S19–S26（VAD 参数、段/轮）
├── runtime.py                  ★ 新增：KvEngine（push/snapshot/restore/capacity）
├── engine.py                   ★ 新增：TurnEngine + 时间线驱动（吸收 decode_rounds）
├── scoring.py                  ★ 新增：S27–S36 纯函数
├── turns.py                    ← 保留签名：StateStream 变 engine 的 shim
├── rounds.py                   ← 保留签名：decode_rounds 变 driver
├── model.py                    ← NativeBlockDecoder 委托 runtime.KvEngine
├── turn_diagnostics.py         ← 删除重算，改为读 trace
├── eval_easyturn.py            ← 装配 engine + scoring；删两处 options 重算
├── evaluate.py                 ← 装配 engine（可选 hold），复用 runtime.score
├── data.py / prepare.py / convert_data.py / audit_data.py / plugin.py / loss.py / vad_start.py / encode_glm.py / prepare_easyturn_archive.py
│                               ← 不动
└── tests/
    ├── golden/                 ★ 新增：行为快照（合成 logits/时间线 + 期望输出）
    └── test_turn_policy_schema.py  ★ 新增：配置校验测试
```

**边界规则**：`policy/` 不知道模型存在；`runtime/` 不知道 hold/bias 存在；`engine/` 是唯一同时持有两边的对象；`scoring/` 只吃事件流。跨层反向调用（例如评测里重算决策）一律禁止。

---

## 4. 目标模块与依赖

```
soulx_swift/
  policy/                 # 纯后处理，无模型依赖
    schema.py             # 加载/校验/fingerprint/describe
    registry.py           # name -> builder；enabled/locked/mutex 强制
    transforms.py         # S01-S04
    block.py              # S05-S07
    events.py             # S08-S17（返回 Intent，不碰 KV）
    segment.py            # S19-S26（含 VAD 参数）
  runtime.py              # KvEngine：push / snapshot / restore / capacity（从 model.py 拆出）
  engine.py               # TurnEngine：组合 runtime + policy；执行 Intent；写 trace
                          # 同时吸收 rounds.decode_rounds 的时间线驱动
  scoring.py              # S27-S36：时钟/窗口/outcome/bootstrap/report，纯函数
  turns.py                # 保留公开 API，内部转调 engine（shim）
  rounds.py               # 保留 decode_rounds 签名，内部转调 engine（shim）
  model.py                # NativeBlockDecoder 保留，内部委托 runtime.KvEngine
  turn_diagnostics.py     # 删掉重算，改为读 trace
```

依赖方向：`policy` 不 import `model`；`runtime` 不 import `policy`；`engine` 依赖两者；`scoring` 只依赖事件 schema；CLI 只做装配。禁止出现"评测模块反向实现一遍决策"（当前 `turn_diagnostics.py:11-78`、`eval_easyturn.py:195-231` 的问题）。

---

## 5. 流程图

### 5.1 全局

```
 prepare/export ─► 模型目录 ──┐
                              ├─► train  (swift plugin + loss) ─► checkpoint
 data convert/audit ──────────┘
 checkpoint ─► engine(在线/离线同一实现) ─► events + trace
                                               ├─► scoring(三时钟/窗口) ─► outcomes
                                               └─► rescore(无模型) ─────► outcomes
```

### 5.2 单块决策（S01–S07 + 回灌）

```
 raw logits [1,5]  ── 永久保留（trace / raw gate）
      │
      ▼  S01 complete_bias (+ S02 gate)
      ▼  S03 minimal FSM / S04 table        (-inf 掩码)
      ▼  S05 argmax  ──► candidate state
      ▼  S06 prev==nonidle && state==idle ? (c>i ? complete : incomplete)
      ▼  S07 raw argmax==complete && rawP(c)<=t && speaking ? complete→nonidle
      │
      ├──► state 作为下一块输入 token 回灌（决定模型历史）
      └──► 进入事件层（S08–S17）
```

### 5.3 事件状态机（S08–S17）

```
               ┌──────────── no pending ────────────┐
               │  state==complete && prev!=complete │
               ▼                                    │
   PENDING(candidate b, deadline = available + h)   │
      │  ├─ 新上升沿 ──────────────► suppress        │
      │  ├─ resume ≤ deadline ─────► CANCEL          │
      │  │     restore KV → feed S13 → replay tail   │
      │  │     → rearm (S15) → 回到 no pending       │
      │  ├─ now ≥ deadline ────────► CONFIRM         │
      │  │     run_confirmed = true                  │
      │  │     (S23) reset segment?                  │
      │  └─ EOF / segment end ─────► DROP            │
      └──────────────────────────────────────────────┘
   pending 期间对外上报 nonidle（S10）
```

### 5.4 调度（S19–S26）

```
 三条单调流：Silero 边沿 E、块可用时刻 B、hold deadline D
 at = min(E, B, D)
   ├─ E: accept_vad → 开段/撤销/结束段（silero-rounds 且 round_end=silero）
   ├─ B: 段激活？push 块（早于 detected-margin 的块 warmup）: 跳过
   └─ D: 确认
 continuous      : 0 ms 开段，永不自动结束
 silero-start    : 首次合格起段后从预卷起点连续到 EOF
 silero-rounds   : confirm / VAD 结束 / EOF 释放 KV，下一次起段开新轮
```

### 5.5 评测（S27–S37）

```
 row → CodeSource(audio_codes | sequence | WAV+encoder)
     → engine(同一配置) → events + trace
     → scoring(clock, window, POS=first / NEG=any) → outcomes
     → 配对 bootstrap（可加 group_key）→ summary.json
 rescore: trace → scoring（0 次前向）
```

---

## 5.6 Mermaid 视图（可直接贴到支持 Mermaid 的编辑器）

### 5.6.1 现状：模块与调用关系（标出重复逻辑）

```mermaid
flowchart TD
    subgraph TRAIN["训练"]
        T1["convert_data.py"] --> T2["plugin.py<br/>SoulXTemplate / SoulXStateLoss"]
        T2 --> T3["model.py<br/>Qwen3Model + state_head"]
        T3 --> T4["loss.py<br/>五类 CE / 目标数归一"]
        T5["prepare.py<br/>扩表 + 烘焙"] --> T3
    end
    subgraph INFER["推理（现状）"]
        I1["vad_start.py<br/>SileroStartGate"] --> I2["turns.StateStream.accept_vad"]
        I3["音频码对 [1,2]"] --> I4["turns.StateStream.push"]
        I2 --> I5["turns._observe / advance"]
        I4 --> I6["model.NativeBlockDecoder.push"]
        I6 --> I7["turns.next_states<br/>S01-S07"]
        I6 --> I5
        I5 --> I8["cancel: restore_feedback + 重放"]
        I4 -.->|"离线回放"| I9["rounds.decode_rounds"]
    end
    subgraph EVAL["评测（现状）"]
        E1["evaluate.py"] --> I6
        E2["eval_easyturn.py"] --> I9
        E2 --> E3["turn_diagnostics<br/>重算一遍决策"]
        E2 --> E4["三时钟 / bootstrap / summary"]
    end
```

### 5.6.2 目标：分层与依赖方向

```mermaid
flowchart LR
    CFG["config/turn_policy.json"] --> SCH["policy/schema.py<br/>校验 + fingerprint"]
    SCH --> TR["policy/transforms.py<br/>S01-S04"]
    SCH --> BL["policy/block.py<br/>S05-S07"]
    SCH --> EV["policy/events.py<br/>S08-S17"]
    SCH --> SG["policy/segment.py<br/>S19-S26"]
    SCH --> SC["scoring.py<br/>S27-S36"]
    TR --> EN["engine.py<br/>TurnEngine"]
    BL --> EN
    EV --> EN
    SG --> EN
    EN --> RT["runtime.py<br/>KvEngine"]
    RT --> MD["model.py<br/>forward + state_head"]
    EN --> TRACE["trace.jsonl"]
    TRACE --> SC
    SC --> SUM["summary.json + fingerprint"]
    CLI["evaluate.py / eval_easyturn.py"] --> EN
    CLI --> SC
```

### 5.6.3 单块决策流水线（S01–S07，顺序固定）

```mermaid
flowchart TD
    R["raw logits [1,5]"] --> S1["S01 complete_bias"]
    S1 --> S2["S02 条件 bias 门（默认关）"]
    S2 --> S3["S03 minimal FSM / S04 白名单（默认关）"]
    S3 --> S5["S05 argmax"]
    S5 --> S6["S06 nonidle→idle 裁决"]
    S6 --> S7["S07 raw complete 门（默认关）"]
    S7 --> ST["state"]
    ST --> FB["回灌：下一块输入 token"]
    ST --> EVT["事件层 S08-S17"]
    R -.->|"raw 分数只读"| S7
```

### 5.6.4 事件状态机（S08–S17）

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Pending: complete 上升沿 deadline=available+hold
    Pending --> Pending: 新上升沿 suppress
    Pending --> Idle: 人声恢复不晚于 deadline CANCEL+回滚+重放
    Pending --> Confirmed: now 不早于 deadline CONFIRM
    Pending --> Idle: EOF 或段结束 DROP
    Confirmed --> Idle: 遇到非 complete
    note right of Pending
        期间对外上报 nonidle
    end note
```

### 5.6.5 撤销回滚时序（S11–S15）

```mermaid
sequenceDiagram
    participant H as Host
    participant E as TurnEngine
    participant K as KvEngine
    participant P as EventPolicy
    H->>E: on_block(audio_ids, available_ms)
    E->>K: push(audio_ids)
    K-->>E: raw logits
    E->>P: on_block(state)
    P-->>E: OpenCandidate(deadline, kv_checkpoint)
    H->>E: on_speech_resumed(t)
    E->>P: on_resume(t)
    P-->>E: CancelIntent(feedback=incomplete)
    E->>K: restore(kv_checkpoint, incomplete)
    loop hold 内已输入的块
        E->>K: push(audio_i)
        E->>P: step(logits_i) 只更新内部状态
    end
    E->>P: rearm(incomplete)
    E-->>H: cancel 事件 + trace
```

### 5.6.6 评测流程（S27–S37，含 rescore）

```mermaid
flowchart LR
    D["JSONL / manifest / WAV"] --> CS["CodeSource<br/>codes / sequence / encode_glm"]
    CS --> EN["engine（与在线同一配置）"]
    EN --> TR["trace.jsonl"]
    EN --> EV["events"]
    EV --> SC["scoring<br/>时钟 / 窗口 / POS首 / NEG任意"]
    TR --> SC
    SC --> OUT["outcomes.jsonl"]
    OUT --> BT["配对 bootstrap + group_key"]
    BT --> SUM["summary.json"]
    TR -.->|"rescore：0 次前向"| SC
```

### 5.6.7 实施阶段

```mermaid
flowchart LR
    P0["P0 冻结 golden"] --> P1["P1 配置 schema"]
    P1 --> P2["P2 S01-S07 抽取"]
    P2 --> P3["P3 S08-S26 + Engine"]
    P3 --> P4["P4 CLI 接线"]
    P4 --> P5["P5 scoring + rescore"]
    P5 --> P6["P6 新策略（默认关）"]
```

---

## 6. 在本目录的重构步骤

| 阶段 | 新增 | 修改 | 验收 |
|---|---|---|---|
| **P0 冻结行为** | `tests/golden/`（合成 logits/时间线用例 + 由当前代码生成的期望值）、`tests/test_golden_policy.py` | 无 | 45 项通过；golden 生成确定；golden 与当前代码一致 |
| **P1 配置骨架** | `policy/__init__.py`、`schema.py`、`registry.py`、`tests/test_turn_policy_schema.py` | 无 | `python -m soulx_swift.policy.schema --config config/turn_policy.json --check` 打印 describe/fingerprint；非法值全部报错 |
| **P2 分数/块抽取** | `policy/transforms.py`、`policy/block.py` | `turns.next_states` 转调 pipeline；`turn_diagnostics.candidate_decisions`、`eval_easyturn.decode_hold` 删掉重算 | golden 逐字段一致；45 项通过 |
| **P3 事件/分段 + 引擎** | `runtime.py`、`policy/events.py`、`policy/segment.py`、`engine.py` | `StateStream`/`decode_rounds` 变 shim；`vad_start` 参数化 | golden 事件一致；在线/离线对拍；回滚重放测试 |
| **P4 CLI 接线** | `--turn-config`、`--set`、`SOULX_TURN_POLICY` 环境变量 | `evaluate.py`、`eval_easyturn.py` | 用默认配置在现有数据上重跑，`summary.json` 指标与重构前逐位一致 |
| **P5 计分抽取** | `scoring.py`、`rescore` 子命令、`group_key` bootstrap | `eval_easyturn.py` 计分段 | rescore 复现 summary；`group_key=null` 时与旧 bootstrap 一致 |
| **P6 新策略** | 按 `reserved_for_future` 逐个实现（默认关） | — | 每个策略单独 commit + 配对评估报告 |

代码量预估：新增约 700 行（含测试）、修改约 400 行；P0–P4 完成后，新增一个后处理策略 = 一个类 + 一段配置，不再需要改 `turns.py`/`eval_easyturn.py`。

---

## 7. 兼容与回滚

- 默认配置必须与今日行为逐位一致（P2/P3/P4 的 golden 与指标 diff = 0 是硬验收）。
- 旧导入路径保留：`soulx_swift.turns.StateStream`、`soulx_swift.rounds.decode_rounds`、`soulx_swift.model.NativeBlockDecoder` 签名不变，内部委托。
- 配置默认值写在 `schema.DEFAULTS`，CLI 未传 `--turn-config` 时使用；传环境变量可让在线宿主复用同一份文件。
- 回滚：每个阶段独立可回退（新增文件删除即可）；`turns.py`/`rounds.py` 的 shim 保证外部脚本不受影响。本目录无 git，建议 P0 前先复制一份目录快照。

---

## 8. 风险

1. **在线/离线漂移**：所有策略必须只实现一次（engine），禁止在 eval 里重写；靠 golden + 对拍测试约束。
2. **有记忆策略 + 回滚重放**：S09 的 pending、未来的 N-of-M 都有状态；撤销重放必须 `snapshot/restore`，并加 `strict_replay` 校验。
3. **`previous` 双 owner**：decoder 历史状态与候选检测的 rearm 状态要在 engine 里拆成两个字段（当前是隐式的，`turns.py:186-193`）。
4. **配置膨胀与过拟合**：800 条归档只能支撑少量自由度；dev/report 分离，一次只开一个策略。
5. **指标口径变化**：S28/S29 一旦改（如给 NEG 加窗口），历史结果不可比，必须显式标 `metrics_version`。
6. **性能**：策略层每块只处理 5 个浮点，开销可忽略；真正成本仍是"改历史"类配置需要重新解码。

---

## 9. 四个待确认项：分别是什么、为什么需要你拍板

这四项都不是代码风格问题，而是**会改变"数字是否可比"**的约定：时钟定义、数值精度、指标口径、置信区间。所以在动手前需要你定，定完写进配置的 `locked`/默认值，后续不再反复。

### 9.1 `event_offset_within_block_ms = 40` 是否允许配置

- **它是什么**：事件时间戳的定义 `event_ms = 段起点 + 块号×160 + 40`（`turns.py:283`）。那 40 ms 是 GLM 提码的前瞻——一个 160 ms 块要等最后 40 ms 音频才能出码，所以事件标在块内 40 ms 处。
- **选项 A（建议）**：放进 `contract` 段并 `locked`，只读。它是"物理事实"，不是调参项。
- **选项 B**：允许配置。好处是可以对齐不同的提码器；风险是别人把 event 时钟和音频时钟搞混，历史结果无法比较。
- **你若不定**：配置里我暂时按 A 处理（只读），不影响后续。
- **你只需回答**：同意"只读"吗？

### 9.2 `evaluate.py` 默认 dtype 用 `float32` 还是 `auto`（bf16）

- **它是什么**：`evaluate.py` 现在默认以 fp32 加载模型（`evaluate.py:56`），而 `eval_easyturn` 默认 `auto`（按 checkpoint 的 bf16）。同一个 checkpoint 会得到两套略有差异的数值。
- **选项 A**：保持 fp32。和过去结果逐位一致，但加载约 2.4 GB、慢一倍。
- **选项 B（建议）**：默认 `auto`，保留 `--dtype float32` 作为复现实验的入口。速度和显存都减半；代价是个别平局（`s[c]` vs `s[i]`）或阈值边界可能翻转 1 条录音。
- **你若不定**：我会按 B 实现，但把 dtype 写进 `summary.json`，保证可追溯。
- **你只需回答**：默认值选 A 还是 B？

### 9.3 NEG（incomplete/backchannel）是否要限定"在窗口内"才算误打断

- **它是什么**：现在的口径是 NEG 只要**任何时刻**确认过一次 complete 就计 `false_interrupt`（`eval_easyturn.py:299-300`），哪怕这次确认发生在音频末尾很久之后。POS 则只看首个事件且限定在 `[-150, +600] ms` 窗口里。两边口径不对称。
- **选项 A（建议）**：主指标保持"任意事件"，与历史/归档数字可比；另外新增 `--neg-rule windowed` 作为诊断列，不动主表。
- **选项 B**：直接把主指标改成"窗口内任意事件"。更贴近产品定义，但所有历史数字不能直接比较，必须升 `metrics_version`。
- **你只需回答**：接受"主口径不变 + 新增诊断"吗？

### 9.4 bootstrap 是否按录音/对话分组抽样

- **它是什么**：`paired_summary` 现在是**每条录音独立**有放回抽样（`eval_easyturn.py:342-393`）。同一次谈话切出来的多个片段被当成独立样本，置信区间会偏窄（看起来更"显著"）。
- **选项 A（建议）**：默认 `group_key=null`（行为不变）；数据里有可靠的分组字段（`recording_id`/`conversation_id`）时传 `--group-key`，整组抽样。
- **选项 B**：默认就按 `recording_id` 分组。更诚实，但区间会变宽，且要求每条数据都有该字段。
- **你只需回答**：数据里是否有稳定可靠的组字段、是否愿意默认启用？
