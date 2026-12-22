# 160 ms 五态闭环与 EasyTurn

五态索引依次是 idle、nonidle、complete、incomplete、backchannel。五分类头在每个块最后一个音频位置出 logits。完整词表的 state_llm 对照需使用它原来的推理与计分代码。

## API 五态标签

API 标签中的 `complete` 表示到这个停顿为止，用户已经表达了一个完整意思。例如「我想吃一个梨子」的停顿处可以是 `complete`，下一块「还有苹果」可以直接是 `nonidle`。用这批标签训练的模型，在验证和线上都可选 `--finalize-mode argmax`。每 160 ms 直接输出五个 logits 中得分最高的一类，将该类别的 token 输入下一块。`complete` 和 `incomplete` 后都允许立即接语音。

```bash
python -m soulx_swift.evaluate --model "$CHECKPOINT" --data val.jsonl \
  --output val_argmax.json --finalize-mode argmax
python -m soulx_swift.eval_easyturn --model "$CHECKPOINT" --data "$GLM_MANIFEST" \
  --output easyturn_argmax --finalize-mode argmax --hold-ms 0 240 --trace-blocks
```

线上使用 `decoder = NativeBlockDecoder(model.eval(), finalize_mode="argmax")` 和 `stream = StateStream(hold_ms=240, decoder=decoder)`。在录音起点调用 `start_segment()`。从 `push` 返回的 `state` 或 `reported_state` 读取五态，只用 `push`、`advance` 或 `accept_vad` 返回的确认事件触发回复。宿主需要在音频时钟到达 `deadline_ms` 时推进定时器，同一时刻先交付已观测到的人声恢复。H0 立即确认；H240 从候选块的 `available_ms` 起等待 240 ms。恢复人声会取消待发回复，模型按原预测继续解码。

**为什么加了 hold 仍会误打断？** 默认撤销信号是 Silero 检测到的人声恢复。假设候选在 1000 ms 可用，H240 在 1240 ms 到期。如果到 1160 ms 又出现人声上升沿，待发回复会撤销。如果只有模型输出变成 `incomplete`，没有人声恢复信号，定时器仍会确认。已说完的附和「嗯」后面只有静音时，误判的 `complete` 同样可能到期。持续有声时要连当前有声状态一起拦截，可单独对照 `--cancel-while-voiced`，此项需要 Silero 帧标记。

EasyTurn 内置评分按整条负样本计数。一条 `incomplete` 或 `backchannel` 只要有一次确认就记一次误打断。第一候选撤销以后，后面的新候选仍可被确认。检查 `turn_trace.jsonl` 的 `candidate / cancel / confirm`，用 `trajectory_index` 对应同一候选。`--trace-blocks` 另存逐块 `final_state_id`。比较 H0 和 H240 时，五态和模型历史相同，确认事件和接话延迟可以不同。

## 旧版决策与确认

`complete_bias` 是在 class 2 上一次性加的 logit 偏移，默认 0。argmax 和 nonidle→idle 时的 complete/incomplete 裁决读取同一组调整后的分数。模型下个块的输入使用裁决后的原生状态 token。模型返回的 logits 保留原值。启用撤销回灌时，GLM 评测对每个 bias × hold 组合独立运行模型，音频码相同，反馈历史随撤销而改变。

`soulx_swift.turns.StateStream` 处理产品事件。默认轮内 hold 模式下，在线把解码器绑定到事件流，显式调用 `start_segment(start_ms)` 会同时清空 KV 和待确认候选。默认连续模式从录音 0 ms 起跑。GLM 推理端可以按以下顺序传入每块已映射到 embedding 表的两个 audio ID。

```python
from soulx_swift.model import NativeBlockDecoder
from soulx_swift.turns import StateStream

decoder = NativeBlockDecoder(model.eval(), complete_bias=1.25)
stream = StateStream(hold_ms=160, decoder=decoder, cancel_feedback="incomplete")
stream.start_segment(start_ms)
state, raw_logits, reported_state, events = stream.push(audio_ids, available_ms)  # [1, 2] native IDs
```

host 按同一音频时钟把已观测的人声恢复交给 `stream.advance(now_ms, speech_resumed=True)`，并在 `stream.deadline_ms` 到时调用 `advance`，消费这两个入口返回的事件。同一时刻先交付人声恢复。H0 立即确认。H>0 时，连续 complete 的首块开窗，待确认的 complete 对上层显示 nonidle。截止时及之前的人声恢复撤销候选。此时回到候选块两个音频 ID 之后的 KV 位置，将该块的反馈 token 改为 incomplete，再用修正后的历史逐块重算 hold 内已经输入的音频。重算只更新 decoder 历史，已过去的块不会向 agent 补发事件。人声恢复后的新块可以再次产生候选。确认成功则沿用 complete 历史。预卷音频用 `push(..., warmup=True)` 预热模型。

`--cancel-feedback incomplete` 是默认策略，`nonidle` 可选择另一种反馈。`none` 复核原先只撤销产品事件的行为。一次只保留当前候选的回滚位置和待重放的音频码。全注意力缓存按长度裁剪；采用滑窗的 checkpoint 会保留候选位置的缓存快照。录音结束时先调 `advance(observed_until_ms)` 消费到期事件，再调 `end_segment(reason="eof")` 丢弃尚未到期的候选。外部 Silero 使用 16 kHz/512 样本帧，阈值 0.5，至少 500 ms 静音后才能触发新段，最多回看 500 ms 实际 PCM。短暂停顿后的阈值上升沿也可以撤销 hold。这里的人声恢复时刻取帧**末端**。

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

扫 hold 时，每条需有人声恢复时间列表，或提供同一条已对齐的 16 kHz 单声道文件 `audio` 和 `--silero-jit` 本地模型。列表中的时间是当时已经获得恢复证据的时刻。连续模式用这些上升沿撤销 hold，分轮模式还使用 Silero 的起段和结束标记。可选 `state_label_ids` 和 `block_loss_mask` 启用逐块召回与 complete/incomplete 双向混淆计数。EasyTurn 的单条话语标签不具有逐块标签的含义。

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

对照使用同一五类 checkpoint、同一批 800 条音轨、同一份旧 FSM 表和相同的评分时钟。下列开关分别控制模型反馈与产品事件。

| 设置 | 生效位置与含义 |
| --- | --- |
| `--finalize-mode raw`（默认） | v6 的五类 argmax 与 nonidle→idle 裁决。`--raw-complete-threshold 0.5` 对正在说话时的原始 complete 计算未加 bias 的五类概率。 |
| `--finalize-mode argmax` | API 五态标签。直接使用原始 logits，自动使用 posthoc 和 cancel-feedback none。 |
| `--finalize-mode allowed` | 先加 complete bias，再屏蔽当前状态禁止的转移，取剩余候选的 argmax，并在同一组分数上做 softmax。说话时 complete 候选概率 ≤ 0.5、未说话时 idle 候选概率 ≤ 0.75，均回退到 nonidle，前提是 FSM 允许 nonidle。其余候选直接回灌。阈值可用 `--complete-threshold` 和 `--idle-threshold` 调整。状态转移由传入的表决定。 |
| `--speaking-source segment` / `vad` | segment 在活动轮内为真，预卷中早于起段检测的块按当时尚未起段处理。vad 取该块截止时已经观测到的最近完整 Silero 帧。 |
| `--segment-mode silero-start` / `silero-rounds` | 前者只起段一次，后者根据 `--round-end` 管理轮次。评测省略 `--round-end` 时按每条清单的 `round_code_end` 取值，旧清单缺字段时沿用 silero。explicit 提取的完整码可用于两种回放。 |
| `--hold-scope round`（默认） | 轮次结束时丢弃其未到期候选。在 silero-rounds 模式中，确认也结束轮次。撤销默认回灌 incomplete 并重放。 |
| `--hold-scope posthoc` | 候选归属原始轮次，定时器在录音级运行。Silero end 或宿主显式 end 可立即清 KV，计时继续。截止前或恰在截止时恢复人声即撤销，截止确认时只发布产品事件。此模式使用 `--cancel-feedback none`，固定模型轨迹以比较不同 hold。真正 EOF 时仅处置已观测到录音截止时刻的事件。 |
| `--fsm-table PATH` | 旧 runtime 导出的 JSON 白名单，五个源状态名各映射到允许目标状态名列表。`config/fsm_5class.json` 保留旧转移结构同时允许 `nonidle → backchannel`。`--minimal-fsm` 供独立实验使用。 |
| `--force-first-nonidle` | 段首块（`previous < 0`）若裁决为 `idle` 则改写为 `nonidle` 再回灌（对齐旧 runtime `_is_start == 1` 行为，避免软起音首块注入 `idle` 历史导致后续误打断大幅升高）。 |
| `--cancel-while-voiced` | 确认窗不仅在 Silero 上升沿撤销，只要候选产生瞬间或窗内任意时刻 Silero 仍处于人声状态（`voiced=True`）即撤销候选，减少句中持续说话时的抢话与误打断。 |

> 对齐要点：旧 runtime 中 `_is_speaking` 在常规起段路径从未置 True（`complete_threshold=0.5` 实际未生效），且 `Semantic Complete` 后同时重置解码器与 Silero VAD。因此在 `soulx_swift` 对齐旧 runtime 或生产部署时，推荐组合 `--segment-mode silero-rounds --round-end explicit --finalize-mode allowed --fsm-table config/fsm_5class.json --complete-threshold 0 --force-first-nonidle --cancel-while-voiced`（不开启 `--reset-on-candidate`，避免未确认早触发后解码器被提前关闭导致漏判）。

每个合格起点从最多 500 ms 实际预卷 PCM 重新提码，复用 GLM 的 960 ms 左历史、160 ms 当前块和 40 ms 前瞻。完全位于首个人声帧之前的块只预热。语音确认、撤销与超时使用录音的绝对音频时刻。无起段样本也参与评分。分段后的块位置与原录音网格可能不重合，因此此模式只计算录音级指标。逐块标注指标请使用连续模式。

先在 tokenizer 环境用原便携包或带 WAV 路径的旧 GLM 清单生成新清单。命令从本仓库根目录执行。

```bash
PYTHONPATH="$SOULX_DUPLUG${PYTHONPATH:+:$PYTHONPATH}" "$GLM_PYTHON" -m soulx_swift.encode_glm \
  --data easyturn-zh-aligned-800/manifest.jsonl --output easyturn-zh-aligned-800/glm-rounds.jsonl \
  --glm-tokenizer "$GLM_TOKENIZER" --silero-jit "$SILERO_JIT" --round-end explicit --device cuda --batch-size 8
```

在五类 checkpoint 的环境中运行以下 Bash 命令，`OLD_FSM` 指向此次旧 runtime 实际使用的表。下面五组共享音频、预卷、bias、H240、窗口与 confirmed 时钟。A 对应用户报告的 v6 基线（all 接话/抢话/漏判/误打断为 85.0/9.5/5.5/48.2）。B 只更改候选裁决。C 与 B 对照，隔离轮末截断的影响。D 与 C 对照，检验保留跨轮候选及独立模型轨迹后的结果。E 与 D 只差模型裁决为 complete 时是否立即结束 decoder 轮次。

```bash
common=(--model "$CHECKPOINT" --data easyturn-zh-aligned-800/glm-rounds.jsonl
  --bias 1.5 --hold-ms 240 --window-ms -150 800 --event-time confirmed
  --segment-mode silero-rounds --speaking-source segment --fsm-table "$OLD_FSM"
  --complete-threshold 0.5 --nonidle-min-complete-prob 0)

python -m soulx_swift.eval_easyturn "${common[@]}" --round-end explicit \
  --finalize-mode raw --hold-scope round --cancel-feedback incomplete --output alignment_A
python -m soulx_swift.eval_easyturn "${common[@]}" --round-end explicit \
  --finalize-mode allowed --hold-scope round --cancel-feedback incomplete --output alignment_B
python -m soulx_swift.eval_easyturn "${common[@]}" --round-end silero \
  --finalize-mode allowed --hold-scope round --cancel-feedback incomplete --output alignment_C
python -m soulx_swift.eval_easyturn "${common[@]}" --round-end silero \
  --finalize-mode allowed --hold-scope posthoc --cancel-feedback none --output alignment_D
python -m soulx_swift.eval_easyturn "${common[@]}" --round-end silero \
  --finalize-mode allowed --hold-scope posthoc --cancel-feedback none --reset-on-candidate --output alignment_E
```

如果已有旧 runtime 在相同窗口与 confirmed 时钟的逐录音结局，可给各组追加 `--baseline-outcomes "$OLD_OUTCOMES"` 做配对比较。优先核对 incomplete 的误打断分子与分母，同时检查 POS 的抢话与漏判、backchannel 和 real 子集。88.5% 接话与 39.0% NEG 是旧 runtime 的实测对照值，新组合需用训练好的 checkpoint 实测。

`summary.json` 记录有效的 finalize、hold、阈值和各 round-end 策略的录音数。`turn_trace.jsonl` 逐录音记录实际 round-end、候选被改为 nonidle 时的 speaking 与允许集合概率，以及每轮的起点、检测、预热块数、结束原因。跨轮确认、撤销保留原候选的 `round_index`、轮内 `block_index` 与录音内 `trajectory_index`。

`event_ms = round_start_ms + block_index × 160 + 40`。如果在共同的首块标记上测得与旧 `fed` 有固定偏移，可用 `--event-offset-ms N` 仅校准本模型的 event 评分。原始事件字段、hold 到期时间和 confirmed 评分仍使用各自的音频时钟。不要根据命中率选择偏移。旧评分器可通过 `--scorer PATH` 自行处理时钟和窗口。外部基线应导出到已对齐的坐标系。

线上复用 D 时，构造 `NativeBlockDecoder(model.eval(), complete_bias=1.5, finalize_mode="allowed", allowed_next=mask)` 和 `StateStream(240, decoder=decoder, hold_scope="posthoc", speaking_source="segment")`。每段录音创建一个事件流。把每个 512 样本 Silero 帧的标记交给 `accept_vad(mark, start_on_silero=True, end_on_silence=True)`。仅在活动轮次交付 GLM 码，预卷块传对应的 `speaking=` 与 `warmup=`。**轮外也要调度 `deadline_ms` 并消费 `advance` 返回的事件。** 同一时刻先交付人声恢复，再处理到期定时器和音频块。宿主显式结束单轮时调用 `end_segment()`。录音 EOF 则先推进至实际观测截止时刻，再调用 `end_segment(reason="eof")`。

### 对齐首次分歧

旧 runtime 若在模型给出 complete 的时刻收轮，再由外层等待 H240，使用 E。线上对应参数是 `StateStream(..., hold_scope="posthoc", reset_on_candidate=True)`。非预热块经 FSM 和置信度门控最终得到 complete 后，即使产品端还显示 nonidle，decoder 也会在该块的 `available_ms` 清 KV，轮末原因为 `model_complete`。候选在原轮的绝对时钟上等待，恢复人声仍可撤销；下一轮从下一个合格的 Silero 起点及其预卷重建。重启沿用输入清单里的 Silero 起段标记。旧宿主是否同时重置 VAD 及其静音计数，需要和旧起段时刻核对。

在相同的 posthoc 配置下，D 和 E 的首个候选及其确认窗相同。对首候选直接确认的 NEG，单改此后的 reset 无法挽回这次误打断。`diagnostics.<配置>.neg_first_confirm_timing.<标签>.from_first_candidate` 的 `count/known` 给出该标签误打断中首候选直接确认的条数与误打断总条数。它与“确认时已过末个人声帧”的计数回答不同的问题。

从同一条旧、新结果不一致的 incomplete 录音开始，可在 E（或 D）的命令末尾加 `--trace-blocks`，输出到新目录。按轮次和采样时刻逐块核对 `turn_trace.jsonl` 的 `blocks`。

1. 对齐 `rounds.start_ms/detected_ms`、预热块及 `audio_token_ids`。录音相同也可能因预卷起点不同而得到不同音频码。
2. 在首个不同状态处，比较 `previous_state_id`、`raw_logits`、`speaking` 和 `candidate_id`。同一个候选在允许集合内的 `candidate_prob_before_bias` 与 `candidate_prob_after_bias` 都会写出，当前 allowed 模式门控使用后者。
3. 对齐 `final_state_id`、`model_complete` 轮末、下一次起段，再比较候选的 `event_ms` 和产品的 `confirmed_ms`。同一条 NEG 的首候选已经确认时，仅平移 event 时钟不会改变该条结局。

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
