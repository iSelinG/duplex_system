# 五态轮次判定：测评接口与结果设计

日期：2026-12-01  
代码：`serving/server.py`、`serving/eval_client.py`、`serving/web/`  
适用模型：`soulx_swift` 五分类 checkpoint（不是官方 SoulX-Duplug 0.6B）

---

## 0. 一句话

对测评方，主接口不是 candidate/confirm 事件，而是：

```text
每 160 ms 一条 state（时间 + 五态 + 概率）
```

`turn` 只是把 candidate/confirm 合并后的“这一轮什么时候确认”的补充信息。

输出通路：

| 场景 | 接口 | 输出 |
|---|---|---|
| 文件进、流式出 | `POST /v1/turn/stream` | NDJSON，一行一个 `processing/state/turn/done` |
| 文件进、WebSocket | `WS /v1/stream_file` | JSON 消息 `state/turn/done` |
| 实时 PCM | `WS /v1/stream` | JSON 消息 `state/turn/done` |
| 一次算完 | `POST /v1/turn` | 一个 JSON，包含 `states[]`、`turns[]`、`summary` |
| 对接 27B evaluator | `WS /turn` | `turn_state/done`，兼容 `SoulXRemoteAdapter` |

服务本身**不内置 API key**。当前只监听 `127.0.0.1`，通过 SSH 隧道访问；对外时请在 nginx/网关做 TLS、token 和限流。

---

## 1. 为什么之前会看到 candidate / confirm 两行

之前输出的是底层后处理事件：

```text
candidate block 15  event_ms=2440 available_ms=2600 at_ms=2600 deadline_ms=2840
confirm   block 15  event_ms=2440 available_ms=2600 at_ms=2920 deadline_ms=2840
```

这不是两个状态，而是**同一个 complete 的两阶段**：

1. 第 15 帧（音频 2400–2560 ms）模型判为 `complete`；
2. 模型在 2600 ms 才能看到这一帧尾部 + 40 ms 前瞻，于是产生 candidate；
3. `--hold-ms 240` 要求再等 240 ms，`deadline_ms = 2600 + 240 = 2840`；
4. confirm 在 2920 ms 才真正发出，因为服务端只在下一帧（2920 ms 可决策）检查 pending；
   2840 ms 落在两帧之间，不会单独唤醒。

所以：

- `candidate_ms = 2600`：模型第一次说“可能说完了”；
- `deadline_ms = 2840`：逻辑上最早可以确认；
- `confirmed_ms = 2840`：**逻辑确认时间**（新输出用这个）；
- `emitted_ms = 2920`：服务端实际发出 confirm 的帧边界时间（旧输出的 `at_ms`）。

对测评：

- 评“帧级五态” → 用 `state` 的 `frame_end_ms`；
- 评“什么时候可以接话” → 用 `turn.confirmed_ms`（逻辑截止），不要用 `emitted_ms`；
- 评“服务真实发出时间/调度延迟” → 用 `emitted_ms`。

如果只想要每帧状态、不想要 hold 的延迟，把服务启动参数设为：

```bash
--hold-ms 0
```

此时 candidate、deadline、confirmed 都等于 decision 时间，不会出现 pending。

---

## 2. 时间轴

一帧 160 ms：

```text
frame_start_ms ─────── frame_end_ms
     |                       |
     |<------ 160 ms ------->|
                             |<-- 40 ms lookahead -->|
                             decision_ms = frame_end_ms + 40ms
```

字段：

| 字段 | 含义 |
|---|---|
| `frame_start_ms` | 这一帧在音频中的起点 |
| `frame_end_ms` | 这一帧在音频中的终点；帧级对齐通常用这个 |
| `decision_ms` | 模型真正能看到完整一帧（含 40 ms 前瞻）的音频时刻 |
| `model_state` | 未加 bias 的 raw argmax |
| `state` | 经过 bias / FSM / verdict 等后处理后的五态 |
| `reported` | 直播对外报告态；pending complete 期间是 `nonidle` |
| `confidence` | raw softmax 的最大概率 |
| `probabilities` | 五类 raw softmax |

注意：

- `decision_ms` 会 cap 到 `observed_until_ms`，最后一帧可能小于 `frame_end_ms + 40`；
- `state` 是后处理结果；`probabilities` 是 raw 概率，不含 `--bias`；
- `reported` 不是最终状态；最终 state 用 `state`，最终“可以接话”用 `turn.confirmed_ms`。

---

## 3. 新输出的 JSON

### 3.1 `state`

```json
{
  "type": "state",
  "block": 10,
  "frame_start_ms": 1600.0,
  "frame_end_ms": 1760.0,
  "decision_ms": 1800.0,
  "model_state": "complete",
  "state": "complete",
  "reported": "nonidle",
  "confidence": 0.609457,
  "probabilities": {
    "idle": 0.000078,
    "nonidle": 0.270445,
    "complete": 0.609457,
    "incomplete": 0.120009,
    "backchannel": 0.000012
  }
}
```

- 一帧一条，按 `block` 递增；
- 这是测评的主数据；
- 概率可以保留，用于校准/AUC；不需要时忽略即可。

### 3.2 `turn`

```json
{
  "type": "turn",
  "state": "complete",
  "block": 10,
  "frame_start_ms": 1600.0,
  "frame_end_ms": 1760.0,
  "candidate_ms": 1800.0,
  "deadline_ms": 2040.0,
  "confirmed_ms": 2040.0,
  "emitted_ms": 2120.0
}
```

- 只在 confirm / cancel / drop 时输出一条；
- 不再输出 candidate 和 confirm 两行；
- `confirmed_ms` 是逻辑确认时间；`emitted_ms` 是服务端实际帧边界发出时间；
- `state` 可以是 `complete`、`cancelled`、`dropped`。

取消示例：

```json
{
  "type": "turn",
  "state": "cancelled",
  "block": 15,
  "frame_start_ms": 2400.0,
  "frame_end_ms": 2560.0,
  "candidate_ms": 2600.0,
  "deadline_ms": 2840.0,
  "cancelled_ms": 2760.0
}
```

### 3.3 `done`

```json
{
  "type": "done",
  "request_id": "...",
  "audio_ms": 1616.0,
  "observed_until_ms": 2216.0,
  "trailing_ms": 600.0,
  "states_received": 14,
  "summary": {
    "state_count": 14,
    "state_counts": {"idle": 4, "nonidle": 9, "complete": 1, "incomplete": 0, "backchannel": 0},
    "turn_counts": {"complete": 1, "cancelled": 0, "dropped": 0},
    "first_candidate_ms": 1800.0,
    "first_confirm_ms": 2040.0,
    "first_confirm_frame_end_ms": 1760.0,
    "final_state": "idle"
  }
}
```

`audio_ms` 是原始音频长度，`observed_until_ms` 是补尾静音后的观察截止。

---

## 4. 接口与上传方式

### 4.1 `POST /v1/turn/stream`（推荐给测评）

文件上传 + 流式输出，一个 HTTP 请求完成，最适合“别的服务器上的数据”：

```bash
curl -N -sS \
  -F "audio=@/path/clip.wav" \
  "http://127.0.0.1:8002/v1/turn/stream?sample_id=clip_001"
```

响应是 NDJSON，一行一个 JSON：

```text
{"type":"processing","states":14,"audio_ms":1616.0,...}
{"type":"state","block":0,...}
{"type":"state","block":1,...}
{"type":"turn","state":"complete",...}
{"type":"state","block":12,...}
{"type":"done",...}
```

特点：

- 文件格式必须是 16 kHz 单声道 PCM16 WAV；
- 服务端先收完整文件，再逐帧流式返回结果；
- `sample_id` 会原样写进每一条消息；
- 错误在响应开始前发现时返回 413/415；开始后以 `error` 行结束。

### 4.2 `WS /v1/stream_file`

文件字节走 WebSocket：

```text
client -> {"type":"start","sample_id":"clip_001"}   # 可选
client -> binary WAV chunks
client -> {"type":"end"}
server -> processing / state / turn / done
```

Python：

```bash
python serving/client_example.py \
  --mode file \
  --url http://127.0.0.1:8002 \
  --wav /path/clip.wav
```

### 4.3 `POST /v1/turn`（批量，一次返回）

```bash
curl -sS -F "audio=@/path/clip.wav" http://127.0.0.1:8002/v1/turn
```

返回：

```json
{
  "request_id": "...",
  "audio_ms": 1616.0,
  "observed_until_ms": 2216.0,
  "states": [ ... ],
  "turns": [ ... ],
  "summary": { ... },
  "processing_ms": 571.3
}
```

### 4.4 `WS /v1/stream`（实时 PCM）

用于麦克风/在线场景：发送 16 kHz 单声道 PCM16 原始字节，收 `state/turn/done`。

### 4.5 文件从哪里上传？

服务端**不接受服务器路径参数**（例如 `{"path": "/data/..."}`），这是为了避免任意文件读取。客户端负责读文件、发字节。

同一个服务器：

```bash
cd /data/s00930307/2012_training/soulx-woasr-swift-main-refactor
python serving/eval_client.py \
  --manifest /path/manifest.jsonl \
  --url http://127.0.0.1:8002 \
  --output results/my_run
```

别的服务器：

1. **HTTP NDJSON（推荐）**：对方直接 `curl -N -F audio=@file.wav http://<host>:8002/v1/turn/stream`；
2. **HTTP batch**：`curl -F audio=@file.wav http://<host>:8002/v1/turn`；
3. **WebSocket**：对方运行 `client_example.py --mode file --url http://<host>:8002`；
4. 如果对方不能直连，先 `scp` 到服务机，再在服务机本地调用。

要让别的机器访问，需要把服务从 `127.0.0.1` 放开，或者在网关/SSH 隧道上转发。服务本身没有认证，**不要直接把 8002 暴露公网**。

---

## 5. 批量测评：结果目录与统计

### 5.1 运行

```bash
python serving/eval_client.py \
  --manifest /path/manifest.jsonl \
  --url http://127.0.0.1:8002 \
  --output results/my_run \
  --mode stream        # 或 batch
```

manifest 每行：

```json
{"id":"clip_001","audio":"/path/clip_001.wav","label":"complete"}
```

也兼容 `sample_id` / `audio_path` / `gold_state`。

### 5.2 输出目录

```text
results/my_run/
├── run_manifest.json   # endpoint、模型/config、manifest、模式
├── states.jsonl        # 一行一个 state，带 sample_id
├── turns.jsonl         # 一行一个 turn，带 sample_id
├── samples.jsonl       # 一行一个样本：状态计数、turn 计数、时延、sha256
└── summary.json        # 汇总统计
```

### 5.3 `summary.json`

```json
{
  "n_samples": 800,
  "n_errors": 0,
  "confirmed_samples": 512,
  "state_counts": {"idle": 12000, "nonidle": 9000, "complete": 700, "incomplete": 300, "backchannel": 10},
  "turn_counts": {"complete": 512, "cancelled": 40, "dropped": 2},
  "by_label": {
    "complete": {
      "n": 300,
      "confirmed": 280,
      "state_counts": {...},
      "turn_counts": {...}
    }
  },
  "processing_ms": {"mean": 420.1, "p50": 410.0, "p90": 520.0},
  "wall_s": 350.2,
  "errors": []
}
```

### 5.4 怎么看

- **流式看单条**：`/demo` 页面，或 `client_example.py --mode file`；
- **批量看汇总**：`summary.json`；
- **逐样本看**：`samples.jsonl`；
- **逐帧看**：`states.jsonl`；
- **逐 turn 看**：`turns.jsonl`。

常用命令：

```bash
jq '.summary' results/my_run/summary.json
jq -c 'select(.state=="complete")' results/my_run/states.jsonl | head
jq -c 'select(.state=="complete")' results/my_run/turns.jsonl | head
```

如果要画时间轴/波形，可以把 `states.jsonl` 按 `sample_id` 分组，用 `frame_start_ms/frame_end_ms/state` 画泳道；`turns.jsonl` 画确认点。

---

## 6. 对接 `27B_audio_agent-main` 的 evaluator

那个仓库的 evaluator 不是按 candidate/confirm 打分，而是按帧消费：

```python
Prediction(
  predicted_state=...,
  action=...,
  confidence=...,
  model_timestamp_ms=...,
  raw_output=...,
)
```

因此我们的 `state` 时间线正好是它需要的输入。

### 6.1 推荐：写一个 `ModelAdapter`

在 `src/fdb_decision_eval/adapters/` 新增 `soulx_state.py`，实现：

```python
class SoulXStateAdapter(ModelAdapter):
    model_name = "SoulX-woasr-swift"
    model_version = "v1"
    stateful = True
    uses_transcription = False
```

映射表：

| 我们的 `state` | `PredictedState` | `Action` |
|---|---|---|
| `complete` | `COMPLETE` | `TAKE` |
| `incomplete` | `INCOMPLETE` | `HOLD` |
| `nonidle` | `BARGE_IN` | `STOP_LISTEN` |
| `idle` | `UNKNOWN` | `HOLD` |
| `backchannel` | `USER_BACKCHANNEL` | `CONTINUE` |

关键字段：

```python
Prediction(
  predicted_state=mapped,
  action=action,
  confidence=state["confidence"],
  model_timestamp_ms=int(state["frame_end_ms"]),  # 帧结束点，和参考 adapter 一致
  raw_output=state,
)
```

- `frame_end_ms` 是该帧对应的音频时刻；`decision_ms` 是模型可用时刻；
- 如果 evaluator 需要按可用时刻排队，用 `decision_ms` 做队列时间，但 `model_timestamp_ms` 仍建议填 `frame_end_ms`；
- `turn.confirmed_ms` 用于“接话/确认”类指标；`state` 用于帧级指标。

Adapter 可以走 `WS /v1/stream`（原始 PCM16），也可以每个样本走 `POST /v1/turn/stream`（更简单，但 evaluator 的 `push_audio` 是按 chunk 的，建议用 WebSocket）。

### 6.2 已实现：兼容 `/turn` 协议（推荐先用这个）

`serving/server.py` 已经加了 `WS /turn`，可以直接被 `27B_audio_agent-main` 的现有 `SoulXRemoteAdapter` 调用，不需要改 evaluator 代码。

协议：

```text
client -> {"type":"reset","session_id":"..."}
client -> {"type":"audio","session_id":"...","audio":base64(float32),
           "chunk_start_ms":..., "chunk_end_ms":..., "client_wall_ms":...}
client -> {"type":"end","session_id":"..."}
client -> {"type":"ping","session_id":"..."}

server -> {"type":"turn_state","session_id":"...","state":{...}}
server -> {"type":"done","session_id":"...","frames":N,"summary":{...}}
server -> {"type":"pong","session_id":"..."}
```

`state` 里：

```json
{
  "frame_start_ms": 2400,
  "frame_end_ms": 2560,
  "state": "speak",
  "raw_state": "complete",
  "confidence": 0.61,
  "probabilities": {"idle":0.0,"nonidle":0.27,"complete":0.61,"incomplete":0.12,"backchannel":0.0},
  "kv_cache_len": 34,
  "server_inference_ms": 42.0,
  "audio_available_client_wall_ms": 123456.7
}
```

状态名映射：

- `complete` → `speak`
- `incomplete` → `wait`
- `idle/nonidle/backchannel` 保持不变

关键实现细节：

- `frame_start_ms/frame_end_ms` 输出为 **int**，因为 `SoulXRemoteAdapter` 只在 `frame_end_ms` 是 int 时才设置 `model_timestamp_ms`；
- 一个 WebSocket 连接内用 `session_id -> StreamSession` 维护多个样本，`reset` 清空该 session；
- `end` 时 `append_tail=False`，只处理真实音频，不额外补 600 ms；
- `audio_available_client_wall_ms` 回传当前 chunk 的 `client_wall_ms`，用于实时模式的可用时刻；
- 一次连接内可以有多个 session，样本之间互不串状态。

在 `27B_audio_agent-main` 那边运行（当前 s2tt 环境里 `websocket-client` 已装，CLI 未装也能用 `PYTHONPATH=src`）：

```bash
cd /data/y00957114/27B_audio_agent-main

PYTHONPATH=src python -m fdb_decision_eval.cli run \
  --manifest results/easyturn_zh_800/manifest_gt_ms.jsonl \
  --adapter soulx \
  --endpoint ws://127.0.0.1:8002/turn \
  --chunk-ms 160 \
  --max-samples 2 \
  --output outputs/run_ours
```

或者先 `pip install -e '.[soulx]'`，再直接用 `fdb-decision-eval run ...`。

如果 27B 不在 H200 上，先在 27B 所在机器做隧道：

```bash
ssh -p 22220 -L 8002:127.0.0.1:8002 root@10.44.168.91
# 然后 endpoint 仍是 ws://127.0.0.1:8002/turn
```

已用真实 `SoulXRemoteAdapter` 和真实 `run` 命令验证：

- 1616 ms 音频（不补尾静音）得到 11 条 `turn_state`，`frame_end_ms` 为整数 `160..1760`；
- `complete` 帧映射为 `speak → PredictedState.COMPLETE / Action.TAKE`；
- `model_timestamp_ms` 正确等于 `frame_end_ms`；
- `kv_cache_len` 单调增长，`server_inference_ms` 有值（约 39 ms/帧）；
- 2 条样本的 `run` 正常写出 `prediction_trace.jsonl`、`native_metrics.json`、`native_event_results.jsonl`、`event_results.jsonl`、`summary.json`、`run_manifest.json`。

如果 trace 里出现 `runner_diagnostic: illegal action STOP_LISTEN from LISTENING`，那是 27B 自己的 Agent 状态机诊断；参考 `SoulXRemoteAdapter.NATIVE_POLICY` 也是同样的全局映射，不是我们的服务报错。

因此，**最省事的接法是直接用 `/turn`，把 `--endpoint` 指到我们的服务**；如果以后想减少兼容层，再按 6.1 写原生 adapter。

### 6.3 那套 evaluator 的结果文件

它会写：

```text
prediction_trace.jsonl
native_metrics.json
native_event_results.jsonl/csv
event_results.jsonl/csv
summary.json
run_manifest.json
```

回放 UI：

```bash
fdb-decision-eval replay --output <run_dir> --host 127.0.0.1 --port 18790
```

注意：它回放的是 SoulX 0.6B 的结果，不是我们 `soulx_swift` 的五分类 checkpoint；两套 trace 不要混。

---

## 7. 参考 `duplex_system` 的哪些设计

`duplex_system` 的 `semantic_vad.output` 是：

```json
{
  "raw_state": "...",
  "model_state": "...",
  "state": "...",
  "probabilities": {...},
  "reasons": [...],
  "audio_start_ms": 2400,
  "audio_end_ms": 2560,
  "observed_at_ms": 2600
}
```

我们的映射：

| duplex_system | 我们 |
|---|---|
| `model_state` | `model_state` |
| `state` | `state` |
| `probabilities` | `probabilities` |
| `audio_start_ms` | `frame_start_ms` |
| `audio_end_ms` | `frame_end_ms` |
| `observed_at_ms` | `decision_ms`（或 `turn.emitted_ms`） |
| `reasons` | `notices`（可选） |

borrow 的点：

- 每帧同时保留 `model_state` 和 `state`，便于诊断；
- 音频时间 vs 观测时间分开；
- 批量脚本按类别输出 `n / took_turn / interrupted / premature / latency / states`；
- 浏览器看波形 + 状态泳道。

不 borrow 的点：

- `duplex_system` 用 HTTP 轮询，我们优先 WebSocket/NDJSON；
- 它的状态事件里没有我们的 `turn.confirmed_ms` 语义，评测时不要直接混用。

---

## 8. 版本、复现、安全

每条结果应能回答“这是哪个模型/哪个后处理跑出来的”：

- `run_manifest.json` 记录 endpoint、manifest、`/v1/config`；
- `/v1/config` 包含 `bias`、`hold_ms`、`preset`、`policy_fingerprint`；
- `states.jsonl`/`turns.jsonl` 带 `sample_id`；
- `samples.jsonl` 带 `audio_sha256`。

安全：

- 当前服务无认证，只监听 `127.0.0.1`；
- 通过 SSH 隧道访问是安全的；
- 对外必须加网关 token/TLS/限流，不要直接暴露 8002；
- 服务不保存音频，只做内存处理；结果文件由 `eval_client.py` 写在你指定的 `--output`。

---

## 9. FAQ

**Q：为什么还是有 `turn` 的 `confirmed_ms` 和 `emitted_ms` 两个时间？**  
A：`confirmed_ms` 是逻辑确认时间（`deadline_ms`），`emitted_ms` 是服务端实际在哪个 160 ms 帧边界发出。测评用前者；测调度延迟用后者。

**Q：block 15 为什么 confirm 是 2920，而 deadline 是 2840？**  
A：2840 落在两帧之间；服务端在下一帧 2920 才检查 pending。新输出里 `confirmed_ms=2840`，`emitted_ms=2920`。

**Q：主输出到底是哪一个？**  
A：每 160 ms 的 `state`。`turn` 是补充。

**Q：概率还要不要？**  
A：保留在 `probabilities` 和 `confidence`；主榜可以只看 `state`。

**Q：文件在别的服务器上怎么传？**  
A：用 `POST /v1/turn/stream` 的 multipart 上传（`curl -N -F audio=@file.wav`），或者开 SSH 隧道后调用本机 `127.0.0.1`。服务不接受服务器路径参数。

**Q：批量结果在哪里看？**  
A：`results/<run_id>/summary.json` 看汇总，`samples.jsonl` 看逐样本，`states.jsonl` 看逐帧，`turns.jsonl` 看确认点。

**Q：怎么和 `27B_audio_agent-main` 的指标对齐？**  
A：写一个 `ModelAdapter`，把 `state` 映射成 `PredictedState/Action`，`model_timestamp_ms=frame_end_ms`；或者加一个兼容 `/turn` 端点复用 `SoulXRemoteAdapter`。
