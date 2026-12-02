# 160 ms 五态闭环与 EasyTurn

五态索引依次是 idle、nonidle、complete、incomplete、backchannel。五分类头在每个块最后一个音频位置出 logits。完整词表的 state_llm 对照需使用它原来的推理与计分代码。

## 决策与确认

`complete_bias` 是在 class 2 上一次性加的 logit 偏移，默认 0。argmax 和 nonidle→idle 时的 complete/incomplete 裁决读取同一组调整后的分数。模型下个块的输入使用裁决后的原生状态 token。模型返回的 logits 保留原值。启用撤销回灌时，GLM 评测对每个 bias × hold 组合独立运行模型，音频码相同，反馈历史随撤销而改变。

`soulx_swift.turns.StateStream` 处理产品事件。在线把解码器绑定到事件流，显式调用 `start_segment(start_ms)` 会同时清空 KV 和待确认候选。默认连续模式从录音 0 ms 起跑。GLM 推理端可以按以下顺序传入每块已映射到 embedding 表的两个 audio ID。

```python
from soulx_swift.model import NativeBlockDecoder
from soulx_swift.turns import StateStream

decoder = NativeBlockDecoder(model.eval(), complete_bias=1.25)
stream = StateStream(hold_ms=160, decoder=decoder, cancel_feedback="incomplete")
stream.start_segment(start_ms)
state, raw_logits, reported_state, events = stream.push(audio_ids, available_ms)  # [1, 2] native IDs
```

host 按同一音频时钟把已观测的人声恢复交给 `stream.advance(now_ms, speech_resumed=True)`，并在 `stream.deadline_ms` 到时调用 `advance`，消费这两个入口返回的事件。同一时刻先交付人声恢复。H0 立即确认。H>0 时，连续 complete 的首块开窗，待确认的 complete 对上层显示 nonidle。截止时及之前的人声恢复撤销候选。此时回到候选块两个音频 ID 之后的 KV 位置，将该块的反馈 token 改为 incomplete，再用修正后的历史逐块重算 hold 内已经输入的音频。重算只更新 decoder 历史，已过去的块不会向 agent 补发事件。人声恢复后的新块可以再次产生候选。确认成功则沿用 complete 历史。预卷音频用 `push(..., warmup=True)` 预热模型。

`--cancel-feedback incomplete` 是默认策略，`nonidle` 可选择另一种反馈。`none` 复核原先只撤销产品事件的行为。一次只保留当前候选的回滚位置和待重放的音频码。全注意力缓存按长度裁剪；采用滑窗的 checkpoint 会保留候选位置的缓存快照。EOF 调用 `end_segment()` 丢弃尚未到期的候选。外部 Silero 使用 16 kHz/512 样本帧，阈值 0.5，至少 500 ms 静音后才能触发新段，最多回看 500 ms 实际 PCM。短暂停顿后的阈值上升沿也可以撤销 hold。这里的人声恢复时刻取帧**末端**。

| 事件字段 | 第一块完整、录音从零开始时的含义 |
| --- | --- |
| event_ms | 零基块号 × 160 + 40，首块记 40 ms，归档口径按获确认候选的这个位置评分 |
| available_ms | 模型取得所需输入的音频时刻。本仓库的 GLM 提码器首个完整窗口在 200 ms 可用，EOF 末窗允许补零 |
| deadline_ms / confirmed_ms | 确认窗从 available_ms 起算。H240 的首块最早在 440 ms 确认。confirmed_ms 记录处理确认时的输入音频进度 |

线上事件时间再加实际预卷起点。播放器、调度和推理计算耗时需由服务打墙钟时间。GLM 表示的实际可用时间由上游编码器决定，可传逐块 `available_ms`。复刻旧评测时，先用首块已知触发的样本对齐旧 `fed` 的计数起点。

## 扫描与配对比较

输入 JSONL 一行一条录音。使用相同的音轨、尾静音、参考终点、录音 ID 和判定窗口。GLM 入口接受实际码本索引对 `audio_codes` 或原有 `text/sequence/messages`。填写 `observed_until_ms` 为送入模型的音轨截止时间，含约定的尾静音。`source_audio_end_ms` 是追加静音之前的原始录音终点，`last_voiced_ms` 是末个人声帧的终点。下面是格式示例。

```json
{"id":"clip-1","label":"complete","speech_end_ms":370,"observed_until_ms":480,"audio_codes":[[12,35],[3,8],[11,21]],"speech_resumed_ms":[96]}
```

扫 hold 时，每条需有人声恢复时间列表，或提供同一条已对齐的 16 kHz 单声道文件 `audio` 和 `--silero-jit` 本地模型。列表中的时间是当时已经获得恢复证据的时刻。离线 Silero 只提供撤销证据。可选 `state_label_ids` 和 `block_loss_mask` 启用逐块召回与 complete/incomplete 双向混淆计数。EasyTurn 的单条话语标签不具有逐块标签的含义。

### 现有 EasyTurn-zh 归档口径

仓库内置首个已确认事件评分器，可直接评测。默认窗口取归档音频位置表的闭区间 `[-150, +600] ms`，相对每条正样本的 `speech_end_ms`。complete 和 wait 共 400 条正样本，计入接话、抢话或漏判；incomplete 和 backchannel 共 400 条负样本，有过一次确认就计误打断。迟到和完全无事件都计漏判，并在 `summary.json` 单列。内置评分器同时记录三个时钟。主表和配对 bootstrap 默认使用 `--event-time confirmed`。正样本的评分偏移为 `confirmed_ms - speech_end_ms`，包括取得音频和等待 hold 的时间。显式指定 `--event-time event` 可按获确认候选的块位置复核旧口径。`deadline` 可检验理想定时器的到期时刻。离线回放精确调度到期事件，因此通常有 confirmed = deadline。早于截止或恰在截止恢复人声会撤销候选。NEG 的分子只看是否确认过，切换计分时钟不会改变同一批事件的误打断数。内置评分器对每个配置额外报告假设首块记 200 ms 时哪些录音改变结局（事件位置统一 +160 ms），此诊断只移动评分时间。

```bash
python -m soulx_swift.eval_easyturn --model "$CHECKPOINT" --data "$GLM_MANIFEST" \
  --output "$OUTPUT_DIR" --bias 0 .75 1 1.25 1.5 1.75 2 --hold-ms 0 160 240 --draws 5000
```

每个配置在 `pred_b*_h*/` 下生成三个逐录音文件。

- `zh.jsonl` 存放实际确认事件。`event_time` 指明主表使用的时钟，`clock_scores` 保存三个时钟各自的结局、相对正集终点的偏移及漏判原因。
- `outcomes.jsonl` 保存配对使用的录音 ID、窗口、时钟和结局。
- `turn_trace.jsonl` 记录候选块号、可用时刻、确认、因人声恢复撤销、重复候选被抑制及 EOF 丢弃。GLM 候选同时带原始五类 logits、概率、偏置前后 argmax、是否进入 nonidle→idle 裁决以及候选产生时的反馈类别。发生撤销时，`cancel.feedback_state_id` 记录替换类别，`kv_prefix_tokens` 记录保留的 KV 长度，`replayed_state_ids` 记录按序重算的各块状态。`zero_bias_state_same_history` 只比较同一帧、同一历史，要比较整条 b0 轨迹应把 0 加入 `--bias`。

`summary.json` 的 `metrics` 使用选定时钟做配对 bootstrap。有逐块标签时，`block_metrics_by_config` 分别统计每个 bias × hold 的实时模型预测。事后撤销与重放可在 trace 查看。`diagnostics` 同时报告各时钟的四项指标、迟到与无事件的漏判数、正样本确认延迟 P50/P90、incomplete 与 backchannel 各自的误打断分子与分母，以及首次误打断发生在原始音轨末尾或最后人声帧之后的计数。若 sweep 包含 H0，还会逐 ID 列出 hold 挽回和新增的 NEG 误打断。缺少原始时长、声学标记或 real/synthetic 来源时明确记为未知。EOF 观测规则对四种标签一致。

要对照 800 ms 上界，可以在同一套命令里指定 `--window-ms -150 800 --event-time confirmed`，并给对照系统使用相同窗口和时钟。正样本延迟从 `speech_end_ms` 算起，服务排队与实际开始播放的时间需要另行打点。

内置输出格式标记为 `easyturn_first_event_v1`，包含录音 ID、标签、参考终点、已确认事件列表、首个候选位置、相对偏移、结局以及漏判原因。旧 v4 的行结构和 `fed` 起点尚待用原样例核实。`--window-ms LOW HIGH` 可以覆盖窗口。`--scorer` 可以挂接原评分器，通过 `score(row, events)` 返回旧预测行字典和结局；字典原样写入 `zh.jsonl`。适配器和外部对照的正负集均按 manifest 标签核对。

### 旧 runtime 对齐实验

三个开关可单独启用，默认沿用连续解码。对照建议固定相同的五类 checkpoint、800 条音轨、bias 1.5、H240、`[-150,800]` 和撤销回灌 incomplete，先把 `--nonidle-min-complete-prob` 设为 0。

| 设置 | 生效位置与含义 |
| --- | --- |
| `--raw-complete-threshold 0.5` | 当原始五类 argmax 为 complete、原始 P(complete) ≤ 0.5、当前正在说话、裁决结果仍为 complete 时，改为 nonidle 并回灌。raw nonidle 被 bias 翻转的帧仍由原有的 nonidle 开关控制。 |
| `--speaking-source vad`（默认）/ `segment` | vad 使用截至当前可用音频的最后一个完整 Silero 帧。segment 使用活动轮次，从开段延续到结束；连续模式下覆盖整个录音。应对照旧运行时的 speaking 标志选择。 |
| `--segment-mode silero-start` | 第一次达到 Silero 起段条件后从预卷起点启动，预热模型，之后连续解码到 EOF。用于单独量化起点的影响。 |
| `--segment-mode silero-rounds` | 确认 complete、因果 Silero 段结束或 EOF 时释放待确认状态和 decoder KV。下一次合格的 Silero 起段触发新轮。默认 `--round-end silero` 在观察到至少 500 ms 静音的首个完整帧末端结束。若旧系统只认宿主显式 end，可在提码和评测都加 `--round-end explicit`，此时静音只更新 speaking，等待确认或宿主结束。 |
| `--minimal-fsm` / `--fsm-table PATH` | 最小掩码禁止 idle→complete 和 complete→complete，首块按 idle 查表，保留 backchannel。精确复核可传旧表导出的 JSON 对象，五个源状态名各映射到非空的允许目标状态名列表。二者择一。 |

每个合格起点从最多 500 ms 实际预卷 PCM 重新提码，复用 GLM 的 960 ms 左历史、160 ms 当前块和 40 ms 前瞻。完全位于首个人声帧之前的块只预热。语音确认、撤销与超时使用录音的绝对音频时刻。无起段样本也参与评分。分段后的块位置与原录音网格可能不重合，因此此模式只计算录音级指标。逐块标注指标请使用连续模式。

先在 tokenizer 环境用原便携包或带 WAV 路径的旧 GLM 清单生成新清单。命令从本仓库根目录执行。

```bash
PYTHONPATH="$SOULX_DUPLUG${PYTHONPATH:+:$PYTHONPATH}" "$GLM_PYTHON" -m soulx_swift.encode_glm \
  --data easyturn-zh-aligned-800/manifest.jsonl --output easyturn-zh-aligned-800/glm-rounds.jsonl \
  --glm-tokenizer "$GLM_TOKENIZER" --silero-jit "$SILERO_JIT" --round-end explicit --device cuda --batch-size 8
```

然后在五类 checkpoint 的环境中运行。这里按旧候选事件时钟计分。内置输出同时保存含 hold 延迟的 confirmed 结果。

```bash
python -m soulx_swift.eval_easyturn --model "$CHECKPOINT" --data easyturn-zh-aligned-800/glm-rounds.jsonl \
  --bias 1.5 --hold-ms 240 --cancel-feedback incomplete --nonidle-min-complete-prob 0 \
  --raw-complete-threshold 0.5 --speaking-source vad --segment-mode silero-rounds --minimal-fsm \
  --event-time event --window-ms -150 800 --output alignment_h240
```

从同一新清单逐项比较 continuous、只加 raw 门控、silero-start、silero-rounds，最后加 FSM。优先核对同一 ID 的最早分歧。`turn_trace.jsonl` 中的 `rounds` 保存预卷起点、检测时刻、预热块数、结束时刻和原因。`block_index` 是轮内编号，`trajectory_index` 是录音内实际经过 decoder 的块编号，`suppressed_raw_complete` 使用后者。先核对第一轮何时开始、第一次 complete 从何而来，再看四指标与 real 子集。

`event_ms = round_start_ms + block_index × 160 + 40`。如果在共同的首块标记上测得与旧 `fed` 有固定偏移，可用 `--event-offset-ms N` 仅校准本模型的 event 评分。原始事件字段、hold 到期时间和 confirmed 评分仍使用各自的音频时钟。不要根据命中率选择偏移。旧评分器可通过 `--scorer PATH` 自行处理时钟和窗口。外部基线应导出到已对齐的坐标系。

在线宿主可把每个 512 样本帧交给 `SileroStartGate.push(pcm, probability)`，再把返回值传给 `StateStream.accept_vad(mark, start_on_silero=True, end_on_silence=True)`。使用 `StateStream(..., reset_on_confirm=True, speaking_source="vad")`。返回的新起点和 `mark["pcm"]` 用于初始化本轮 GLM 音频缓冲；仅在活动轮次向 `stream.push` 交付到时的码。预卷块按原块截止时间的 speaking 标志传 `speaking=`，完整前置块传 `warmup=True`。同一时刻先交付 Silero 帧，再处理到期定时器和音频块，消费各入口返回的确认事件。宿主显式结束时调用 `end_segment()`。

### 检查 incomplete 误打断

`--nonidle-min-complete-prob` 默认 0，保留统一 bias。设为 0.30 时，如果当前块原始最高分是 nonidle 且原始五类 softmax 的 P(complete) 低于 0.30，该块跳过正向 complete bias，nonidle 作为模型的下一块历史。达到阈值时仍按给定 bias 裁决。原始类别为其他状态、nonidle→idle 裁决、撤销回放都沿用同一套五类决策逻辑。线上可在 `NativeBlockDecoder` 传入同名的 Python 参数 `nonidle_min_complete_prob`。

以下为配对消融示例。输入模型和音轨、Silero 恢复时刻、尾静音、窗口与时钟须相同。`BASE_OUTCOMES` 指向同一 checkpoint 在 b1.5/H240、门限 0 下的 `pred_b1.5_h240/outcomes.jsonl`。

```bash
python -m soulx_swift.eval_easyturn --model "$CHECKPOINT" --data "$GLM_MANIFEST" \
  --bias 1.5 --hold-ms 240 --cancel-feedback incomplete --event-time confirmed \
  --window-ms -150 800 --nonidle-min-complete-prob 0.30 \
  --baseline-outcomes "$BASE_OUTCOMES" --output ablation_h240_p030
```

看四指标的配对变化，并区分以下三种计数。

- `diagnostics.<配置>.first_confirm_routes_by_label` 每条录音只取首个确认事件，分别统计原始 complete、nonidle 被 bias 翻转、nonidle→idle 裁决及其他来源。可比较 POS 和 NEG 受同一规则影响的比例。
- `neg_vs_baseline` 给出 incomplete/backchannel 各自新增和挽回的误打断录音 ID。提供相同时钟和窗口的旧 runtime 逐条基线也可以比较。只有汇总百分比时无法还原这两组 ID。
- `turn_trace.jsonl` 的 `blocked_nonidle_promotions` 是当前轨迹上被拦的零基块号。多块可能对应同一条录音，也可能稍后仍确认。确认行的 `observed_after_last_voiced` 和 `observed_after_source_end` 分别检查确认时人声是否已结束、是否已进入追加静音。

0.30 仅为待验证工作点。对照降低统一 bias 的方案，在接话率相近时比较误打断、抢话、漏判和确认延迟，再用预留数据检验选定配置。

如果已有 2026-11-23 的本地 API 归档，可重建一致的 800 条输入以及独立的 API 对照。导出器校验逐条 PCM、正集 Silero 终点、API 事件结局，写出可移动的 WAV 和相对路径清单。16 kHz 单声道音频先向上补齐 40 ms，再追加 3000 ms 静音。正集参考终点取最后一帧 Silero 概率严格大于 0.5 的帧末端，帧长 512 样本。导出清单同时包含 hold 所需的因果人声恢复时刻。

```bash
python -m soulx_swift.prepare_easyturn_archive --archive "$API_ARCHIVE" \
  --silero-jit "$SILERO_JIT" --output easyturn-zh-aligned-800
```

归档 WAV 与 ASR 的 `manifest.jsonl` 可直接用于 0.6B 和 1.7B。GLM 入口用下面的命令从相同 PCM 生成 `audio_codes`。在本仓库根目录运行，指定本地 SoulX-Duplug 源码和包含完整 WhisperVQ 编码器、特征提取器配置的 GLM tokenizer 目录。提码使用原有 tokenizer 的 Python 环境；产出的 JSONL 可交给训练 checkpoint 所在的环境。

```bash
PYTHONPATH="$SOULX_DUPLUG${PYTHONPATH:+:$PYTHONPATH}" "$GLM_PYTHON" -m soulx_swift.encode_glm \
  --data easyturn-zh-aligned-800/manifest.jsonl --output easyturn-zh-aligned-800/glm.jsonl \
  --glm-tokenizer "$GLM_TOKENIZER" --device cuda --batch-size 8
```

每 160 ms 取两个 80 ms 音频码，各块独立裁出 960 ms 左历史、当前 160 ms 和最多 40 ms 前瞻。提码器校验 PCM 摘要（清单提供时），保留尾静音和 ID，写入逐块可用时刻及码本摘要。评分时若模型也记录了码本摘要，会检查两者一致。旧版便携包可加 `--archive-manifest "$API_ARCHIVE/manifest.json"` 补回原始长度和来源组；可向评测器传 `--silero-jit` 补提末个人声时刻。已有相同码本的 `audio_codes` 清单也可直接使用。

归档 API 正集用 status 13 所附音频块末端，计算为 `startframe × 10 + len_bytes / 32` ms，逐条复算为窗口内 158、过早 30、漏判 212；负集 126 条误打断。归档 API 的收包时钟用于诊断，四指标主表使用音频位置。这些数值只能校验评分链路。生产 v4 的原始评测数据及五态 checkpoint 效果需要分别验证。

`--baseline-outcomes` 是从对照系统按相同口径导出的逐条 `{"id":"…","outcome":"…"}`。新版文件按所选时钟取结局并校验窗口。归档 API 的对照文件只包含音频块位置，使用它时显式传 `--event-time event --window-ms -150 600`。默认确认时钟的配对比较需要带有确认时刻结局的基线。未传时优先相对同轮 b0/H0，否则相对参数列表的首项。每条记录以 ID 配对，在 POS/NEG 内有放回抽样，同一次抽样用于所有配置。报告给出各指标分子、分母、百分比、相对基线的百分点差及 95% 分位区间。该区间假定录音之间独立；同一次谈话有多个相关切片时应以对话为抽样单位。扫参集上的区间用于探索，最终配置在预留集固定后再报告。

生产 v4 暂时只能用汇总值做描述性对照。v4 的逐录音结局可用于配对 bootstrap；导出包里的 `api_audio_position_outcomes.jsonl` 仅适用于与归档 API 的比较。原线上全词表模型的 bias 数值需在五分类头上重新确认。
