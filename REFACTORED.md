# 本目录是 v6 重构版（Refactored v6）

- 原版 v6 代码：`/data_103/s00930307/train_code/soulx-woasr-swift-main`
- 上游更新包：`/data/s00930307/2012_training/soulx-woasr-swift-main-2612011040`
  （用户从 GitHub `shanjusiyao/soulx-woasr-swift` 下载；压缩包不含 `.git`，
  因此无法保留原仓库 commit 历史。若需要 git 历史，请提供 PAT 或可访问的仓库地址。）
- 本目录：v6 的策略化重构版；默认配置与 v6 **逐条一致**（800×2 hold，
  outcomes 1600/1600 完全相同），上游新增策略以开关形式合入。

## 1. 目录职责

```
soulx-woasr-swift-main-refactor/
├── soulx_swift/                推理 + 后处理 + 评测
│   ├── policy/                 ← 所有策略的实现与开关
│   │   ├── config.py           默认值、presets、校验、fingerprint
│   │   ├── core.py             分数变换 + 块级决策
│   │   └── events.py           事件流（hold/cancel/rollback + 上游策略）
│   ├── model.py                NativeBlockDecoder（KV + 决策委托）
│   ├── rounds.py               时间线驱动
│   ├── turns.py                兼容层（StateStream = EventStream）
│   ├── eval_easyturn.py        事件级评测 CLI（支持 --turn-config / --preset）
│   ├── evaluate.py             块级闭环评测
│   ├── block_clock.py          ← 上游 160ms/40ms 时钟助手（新增）
│   └── ...
├── config/
│   ├── turn_policy.json        全量开关（默认 = v6）
│   ├── turn_upstream_261201.json  ← 上游推荐组合（6 类限制结合）
│   ├── fsm_5class.json         ← 上游五分类 FSM（允许 nonidle→backchannel）
│   └── turn_balanced.json      本机 800 条调出的平衡工作点
├── training/                   训练（原样迁出）
└── tests/                      63 passed / 3 skipped
```

## 2. 上游 2026-12-01 新增策略与映射

| # | 上游策略 | 语义 | 本仓库开关 | 状态 |
|---|---|---|---|---|
| 1 | `finalize_mode=allowed` | 先加 bias、再按 FSM 屏蔽，argmax；对同一组分数做 softmax；弱 complete（speaking，P≤complete_threshold）或弱 idle（非 speaking，P≤idle_threshold）回退 nonidle | `block.nonidle_to_idle_verdict.enabled=false` + `score.confidence_correction.enabled=true` | 开 |
| 2 | `complete_threshold` | complete 置信度阈值 | `score.confidence_correction.complete_max_prob` | 0.0（上游推荐 0） |
| 3 | `idle_threshold` | idle 置信度阈值 | `score.confidence_correction.idle_max_prob` | 0.75 |
| 4 | `fsm_5class` | 保留旧转移结构并允许 `nonidle→backchannel` | `score.fsm.table.allowed` = `config/fsm_5class.json` | 开 |
| 5 | `force_first_nonidle` | 段首块（`previous<0`）若为 idle 且 FSM 允许 nonidle → nonidle | `block.force_first_nonidle.enabled` | 开 |
| 6 | `cancel_while_voiced` | 候选产生时或窗口内只要 Silero `voiced=True` 就撤销（不只上升沿） | `events.cancel.while_voiced` | 开 |
| 7 | `hold_scope=posthoc` | hold 计时跨轮、录音级运行；轮结束清 KV 但保留候选 | `events.hold_scope` | 开 |
| 8 | `reset_on_candidate` | 模型判 complete 后立即结束 decoder 轮次（`model_complete`） | `events.reset_on_candidate` | 关（上游推荐组合关闭） |
| 9 | `round_end` 继承 | 省略 CLI 时按每条清单的 `round_code_end`；explicit/silero | `segment.round_end` + 行字段 | explicit |
| 10 | `speaking_source` | `vad` 用最近完整 Silero 帧；`segment` 用活动轮 | `segment.speaking_source` | segment |
| 11 | `trace_blocks` | 逐块决策写入 trace | CLI `--trace-blocks` | 可选 |
| 12 | `minimal_fsm` | 禁 idle/complete→complete | `score.fsm.minimal.enabled` | 关（与 fsm_5class 互斥） |
| 13 | `raw_complete_threshold` | 旧 v6 的弱 complete 降级 | `block.raw_complete_gate` | 关（finalize=allowed 下替代裁决） |
| 14 | `nonidle_min_complete_prob` | 条件 bias 门 | `score.conditional_bias_gate` | 关（上游推荐 0） |
| 15 | `block_clock` | 160ms 块 + 40ms 前瞻的时钟助手 | `soulx_swift/block_clock.py` | 已移植 |
| 16 | `encode_glm` causal-block 校验 | 防止 WhisperVQ `quantize_causal_block_size` 与 12 不符 | 未移植（数据准备侧工程保护） | — |
| 17 | loss 向量化 / prepare audio families | 训练侧工程改动 | 未移植（训练侧） | — |

> 1/11/13 与 2 是互斥或替代关系，不能同时"全开"；`config/turn_upstream_261201.json`
> 是上游文档推荐的 **6 类限制结合**（1–7 + 9–10），对应第四行 91.25/2.5/6.25/40。

## 3. 运行上游组合

```bash
python -m soulx_swift.eval_easyturn \
  --model /data/.../checkpoint-27759 \
  --data /data/s00930307/tmp/easyturn_coded_rounds_tail800.jsonl \
  --output out_upstream --device cuda --dtype bfloat16 \
  --turn-config config/turn_upstream_261201.json \
  --hold-ms 320
```

或使用 preset：

```bash
python -m soulx_swift.eval_easyturn ... --preset upstream_261201 --hold-ms 320
```

## 4. 验证与结果

### 4.1 单元/契约

`63 passed, 3 skipped`（新增 `force_first_nonidle`、`cancel_while_voiced`、upstream preset 测试）。

### 4.2 与上游代码逐条一致

同一 checkpoint（`light_v1_main5class_1ep/checkpoint-27759`）、同一 800 条清单、
同一组合（`finalize=allowed + fsm_5class + force_first_nonidle + cancel_while_voiced
+ posthoc hold + explicit round end`）：

| hold | 上游 2612011040 | 本重构版 |
|---|---|---|
| 320 | 90.0 / 4.75 / 5.25 / 39.5 | 90.0 / 4.75 / 5.25 / 39.5 |
| 400 | 90.75 / 3.25 / 6.00 / 38.75 | 90.75 / 3.25 / 6.00 / 38.75 |

逐条 `outcomes.jsonl`：**800/800 完全一致**（H320）。

### 4.3 用户四行数据

| 行 | 配置 | 结果（all；real 括号） | 复现情况 |
|---|---|---|---|
| 1 | 旧 hybrid runtime，bias1.5 / hold400 | 88.5/4.2/7.3/39.0（93/0/7/35） | **逐位一致**（`hold_eval_800.out`） |
| 2 | 旧 hybrid runtime，bias2 / hold400 | 90.8/5.5/3.7/53.0（96.5/0.5/3/51.5） | **逐位一致** |
| 3 | 旧 hybrid runtime，bias2.5 / hold400 | 91.8/5.8/2.4/66.2（97.5/0.5/2/69） | **逐位一致** |
| 4 | 6 类限制结合，261128 蓝区 | 91.25/2.5/6.25/40.0（93.5/0/6.5/33），664ms | **未精确复现** |

第四行在本仓库可用的两个清单/checkpoint 上最接近的结果：

| 配置 | all 接/抢/漏/误 | real | P50/P90 |
|---|---|---|---|
| 上游组合 H240 | 87.75/7.00/5.25/40.5 | 93.5/1.0/5.5/34.0 | 504/580 |
| 上游组合 H320 | 90.00/4.75/5.25/39.5 | 94.5/0.0/5.5/32.5 | 584/660 |
| 上游组合 H400 | 90.75/3.25/6.00/38.75 | 93.5/0.0/6.5/31.5 | **664**/740 |
| ckpt-26000 H400 | 91.00/3.25/5.75/39.25 | 94.0/0.0/6.0/32.5 | 664/740 |
| **目标行 4** | **91.25/2.50/6.25/40.0** | **93.5/0.0/6.5/33.0** | **664** |

观察：目标行的 664ms 正好等于上游组合 H400 的 **P50**（不是 P90）；指标与 H400/ckpt-26000
相差 ≤1.25 个点。差异很可能来自蓝区测试使用的不同 manifest（参考终点/尾静音/切片）
或未公开的第 6 类限制；仅凭本机 800 条 `tail800` 清单无法唯一反推。

> 若要精确复现第 4 行，请提供该次蓝区测试的 **manifest、checkpoint、完整命令/配置**；
> 代码路径已经与上游 2612011040 逐条对齐，给定同样输入即可复现。

## 5. 训练侧未移植项

上游还带了三个训练/数据准备侧工程改动：`encode_glm` 的 `quantize_causal_block_size==12`
校验、`loss.transition_weight` 张量向量化、`prepare` 复用 `audio_families`。它们不影响
推理策略与四指标，未并入本次推理重构；需要时可单独 cherry-pick。
