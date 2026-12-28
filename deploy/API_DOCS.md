# SoulX 流式语义 VAD 对外接口文档（多路 WebSocket 服务）

> 本文的五态字段适用于原模型。实验分支的[四态接口说明](../docs/turn_intent.md)新增了话权概率和打断候选。请以 `ready.states` 和 `ready.config` 为准。

> **文档版本**：`v2.1`（更新于 `2026-12-12`，对齐线上 `checkpoint-1370` 生产后处理与状态机保护）
>
> 本文档面向**业务网关 / 演示端 / 前端 / 客户端开发者**，说明如何接入部署在 `9.15.87.9:8765` 的 SoulX 流式语义 VAD（End-of-Turn 判停）服务（基于 `shanjusiyao/soulx-woasr-swift` + `checkpoint-1370` + `GLM-4-Voice WhisperVQ` + `Silero VAD v6.2.1`）。

---

## 1. 服务地址与运行规格

- **WebSocket 主入口（支持多路并发）**：`ws://9.15.87.9:8765/ws`（兼容别名：`ws://9.15.87.9:8765/turn`）
- **集群健康检查（已开 CORS `*`）**：`GET http://9.15.87.9:8765/health`
- **Web 在线文档 & 多路联调台**：`GET http://9.15.87.9:8765/`（别名 `GET http://9.15.87.9:8765/api-docs`）
- **Web 可视化实时演示页**：`GET http://9.15.87.9:8765/demo`
- **内置测试音频列表**：`GET http://9.15.87.9:8765/api/demo-wavs`

> **端口提醒**：对外业务服务端口固定为 **`8765`**（`ws://9.15.87.9:8765/ws`）；请勿与该服务器的 SSH 运维登录端口（`37686`）混淆。

### 服务端算力与实测性能
- **模型与组件**：
  - 声学分词编码器：`GLM-4-Voice WhisperVQEncoder`（`block_size=12`，`FP32`，每 `160 ms` 块提取 2 个音频码本 token，右前瞻 `40 ms`）
  - 语义五态解码器：`SoulX Qwen3-0.6B`（**`checkpoint-1370`**，`BF16`，`StaticCache` 静态 KV）
  - 语音起停检测：`Silero VAD v6.2.1`（CPU `16 kHz`，`32 ms` 帧长）
- **硬件与线上并发架构**：
  - 独立容器 `soulx-vad-ws`，当前绑定物理 **Ascend 910B3 NPU `5, 6` 号卡**；
  - 2 卡 × 3 进程 = **6 个独立 Worker**（`c5-w0..2`、`c6-w0..2`），每个 Worker 预置 **4 个 `NPUGraph` 会话槽位**（集群共 **24 个静态图加速槽位**）；
  - 路由层按 **Least-Connections（最少连接）+ 跨卡轮询（5↔6）** 粘性分发，精度与 PyTorch Eager 100% 一致（`codebook_sha256` 强校验）。
- **实测单块推理延迟（每 160 ms 音频块，不含确认窗 `hold_ms`）**：
  - 单路实时 WebSocket：P50 **`~25.0 ms`** / P90 **`~27.3 ms`**
  - 10 路同时开口流式并发：P50 **`~35.7 ms`** / P90 **`~73 ~ 88 ms`**
  - 单卡 `< 30 GB` 显存极限容量参考（4-worker × 15 槽，`~25.8 GiB`）：910B3 单块推理 `< 160 ms` 不积压可跑 `16~18` 路 100% 同时说话（`< 300 ms` 可达 `32~34` 路）；折算 Ascend 910B4（`32 GB`）结合 `30%~40%` 双工说话占空比，单卡可稳定支撑约 **`25 ~ 35` 路同时在线通话**。

---

## 2. 多路并发接入方式（客户端核心规范）

1. **一路语音流 = 一条独立 WebSocket 连接**
   - 需要同时处理 `N` 路通话时，并行创建 `N` 个 `WebSocket` 连接即可。
   - 强烈建议在 URL 中传入唯一的 `session_id`（如通话 UUID 或 `stream-01`），服务端所有下行 JSON 事件均会回带该 `session_id`。
2. **连接粘性与长连接自动复位**
   - 建连瞬间路由层自动分配最空闲的 Worker 并全程粘性绑定，会话间的 Silero 状态、音频缓冲与 Qwen3 KV Cache 完全隔离。
   - **长连接免手动 `reset`**：在默认 `silero-rounds` + `round_end=explicit` 模式下，每次触发 `turn_complete` 后持续静音满 `800 ms`（`post_turn_reset_silence_ms`），或处于 `idle` / `backchannel` 持续静音满 `4000 ms`（`idle_reset_silence_ms`），服务端会**自动关闭当前轮次并清空 KV Cache**，用户再次开口即自动开启下一轮（`round_index` 递增）。客户端也可在机器人播报结束或打断时主动发送 `{"type": "reset"}`。
3. **音频格式与推流规范**
   - 必须为 **16,000 Hz、单声道** 原始 PCM（**不要带 44 字节 WAV 文件头**）：
     - `format=pcm16`（默认）：signed 16-bit PCM little-endian（`Int16Array`，每采样 2 字节）。
     - `format=float32`：IEEE 754 float32 little-endian（`Float32Array`，范围 `[-1.0, 1.0]`，每采样 4 字节）。
   - 推荐通过 **WebSocket 二进制帧（Binary）** 实时发送，每包 **`20 ms`（640 B）** 或 **`32 ms`（1024 B）**；服务端已做零抖动尾采样触发，无需在客户端攒满 `160 ms` 再发。
   - **注意**：长通话推流时，客户端**必须同时保持异步接收协程/回调消费服务端下行 JSON 消息**，避免 TCP 接收缓冲区写满导致连接被重置。
4. **判停（EOT）双通道保障机制与体感延迟构成**
   - **主通道（语义完整 `reason="semantic_complete"`）**：模型输出 `complete` 并经 `hold_ms`（默认 **`120 ms`**）静音确认未恢复说话后立即触发。典型判停总延迟（`judgment_latency_ms`，从最后有声帧起算）约 **`360 ~ 560 ms`**。
   - **静音防卡死保护（`max_silent_nonidle_chunks=1`）**：当前端降噪（如 AudioNR）将尾音压成纯静音时，若 Silero 连续确认 **2 个**完整 `160 ms` 块完全无声，服务端禁止外层状态继续停留在 `nonidle`，强制按合法静音状态机收敛到 `{complete, incomplete}` 或 `idle`（不污染底层 Qwen3 KV 历史），杜绝静音帧卡在 `nonidle` 漏触发 EOT。
   - **兜底通道（自适应静音超时 `reason="incomplete_adaptive_timeout" | "silence_max_timeout"`）**：当用户语句未说完（`incomplete`）但随后长时间沉默不再继续时，服务端根据排除 `nonidle` 后的完句置信度在 **`440 ms ~ 1500 ms`** 之间动态计算等待时长，超时未恢复说话则自动触发兜底 `turn_complete`。**若模型识别为 `backchannel`（如“嗯”“对”附和词），则自动豁免兜底，绝不误抢话**。

---

## 3. HTTP 接口说明

### 3.1 `GET /health`
检查所有 Worker 的在线状态、模型版本、默认会话参数、活跃会话数及 `NPUGraph` 槽位余量。

**线上真实响应示例**：
```json
{
  "status": "ok",
  "workers_ready": 6,
  "workers_total": 6,
  "active_sessions": 0,
  "ascend_rt_visible_devices": "5,6",
  "whisper_graph": true,
  "codebook_sha256": "309c7c259948a33ebca846392e13c86cbbb41832e4a300aaed5bee25a630e784",
  "codebook_verified": true,
  "encoder_dtype": "float32",
  "dtype": "bfloat16",
  "checkpoint": "/workspace/models/checkpoint-1370",
  "fsm_table": null,
  "default_config": {
    "format": "pcm16",
    "segment_mode": "silero-rounds",
    "round_end": "explicit",
    "complete_bias": 0.0,
    "hold_ms": 120,
    "hold_scope": "posthoc",
    "cancel_feedback": null,
    "finalize_mode": "argmax",
    "speaking_source": "vad",
    "raw_complete_threshold": null,
    "idle_threshold": 0.75,
    "nonidle_min_complete_prob": 0.0,
    "minimal_fsm": false,
    "force_first_nonidle": false,
    "cancel_while_voiced": true,
    "reset_on_candidate": false,
    "vad_threshold": 0.5,
    "min_silence_ms": 500,
    "pre_roll_ms": 500,
    "incomplete_timeout_max_ms": 1500,
    "incomplete_timeout_min_ms": 440,
    "incomplete_timeout_pref": 0.55,
    "incomplete_timeout_gamma": 1.5,
    "incomplete_timeout_exclude_nonidle": true,
    "max_silent_nonidle_chunks": 1,
    "silent_complete_min_prob": 0.05,
    "post_turn_reset_silence_ms": 800,
    "idle_reset_silence_ms": 4000,
    "emit_vad": false,
    "emit_transitions": true
  },
  "qwen_graph_slots_total": 24,
  "qwen_graph_slots_free": 24,
  "workers": [
    {
      "name": "c5-w0",
      "port": 18801,
      "router_active": 0,
      "status": "ok",
      "device": "npu:0",
      "whisper_graph": true,
      "qwen_graph_slots_free": 4,
      "qwen_graph_slots_total": 4,
      "active_sessions": 0
    }
  ]
}
```

### 3.2 `GET /api/demo-wavs` 与 `GET /api/demo-wavs/{name}`
供演示端直接拉取内置的 6 条 `EasyTurn-zh` 真实 WAV（3 条 `complete` + 3 条 `incomplete`）做多路联调测试。

---

## 4. WebSocket 连接参数

**推荐生产连接 URL（直接使用服务端最优默认参数，仅需传 `session_id`）**：
```text
ws://9.15.87.9:8765/ws?session_id=stream-01
```

> **版本升级重要提示**：旧版文档示例中的 `complete_bias=1.25&hold_ms=160` 针对早期 `checkpoint-27759`；当前线上 `checkpoint-1370` 默认采用 **`finalize_mode=argmax`**（无偏五态 argmax 解码，此时 `complete_bias` 固定归零）与 **`hold_ms=120`**、**`round_end=explicit`**、**`incomplete_timeout_max_ms=1500`**。客户端如无特殊定制需求，**建议不覆盖这些旧参数**，直接复用服务端默认配置即可。

所有参数均可选，也支持建连后发送 `{"type": "config", ...}` 热更新（会重置当前会话状态）：

### 4.1 常用核心参数

| 参数名 | 类型 | 默认值 | 说明 |
| --- | --- | :---: | --- |
| `session_id` | string | 随机 12 位 hex | 会话 ID（强烈推荐显式传入），所有下行事件均回带此字段 |
| `format` | string | `pcm16` | 上行 PCM 编码格式：`pcm16`（int16 LE）或 `float32` |
| `segment_mode` | string | `silero-rounds` | `silero-rounds`（Silero 起段分轮，推荐）；`silero-start`（仅首次起段）；`continuous`（全程连续送入语义模型） |
| `round_end` | string | `explicit` | `explicit`（推荐：保持轮次直到触发判停或自动超时清 KV，防止 500ms 停顿过早掐断上下文）；`silero`（静音满 `min_silence_ms` 立即收轮） |
| `finalize_mode` | string | `argmax` | `argmax`（推荐：原生五态 argmax + 事后确认窗，适配 `checkpoint-1370`）；兼容旧模式 `raw` / `allowed` |
| `hold_ms` | int | `120` | `complete` 事后确认窗时长（ms）；窗口内若 Silero 检测到恢复说话则自动撤销候选 |
| `cancel_while_voiced` | bool | `true` | 当 Silero 实时处于 `voiced=true` 发声态时，若出现过早候选则立即撤销防抢话 |
| `vad_threshold` | float | `0.5` | Silero VAD 人声判定阈值 `[0, 1]` |
| `min_silence_ms` | int | `500` | Silero 判定单段人声结束所需的最小静音时长（ms） |
| `pre_roll_ms` | int | `500` | Silero 起段时向前携带的预卷音频长度（ms） |
| `emit_vad` | bool | `false` | `false` 仅推送 VAD 起停边沿事件；`true` 每 `32 ms` 推送一次（供前端绘制实时 VAD 曲线） |
| `emit_transitions` | bool | `true` | 是否推送 `candidate / confirm / cancel / fallback_arm / kv_reset` 等状态流诊断事件（生产网关可传 `0` 减少消息量） |

### 4.2 静音防卡死、自适应兜底与自动清 KV 参数（生产增强）

| 参数名 | 类型 | 默认值 | 说明 |
| --- | --- | :---: | --- |
| `max_silent_nonidle_chunks` | int | `1` | 允许连续完全静音的 `160 ms` 块维持 `nonidle` 的最大块数。默认 `1` 表示第 **2** 个连续全静音块起禁止输出 `nonidle`（`prev==nonidle` 时限制在 `{complete, incomplete}` 内裁决，否则收敛为 `idle`）；传 `-1` 关闭 |
| `silent_complete_min_prob` | float | `0.05` | 触发上述连续静音禁 `nonidle` 时，选择 `complete` 所需的最低原始 `p_complete` 门槛（且需 `p_complete > p_incomplete`），否则走 `incomplete` 自适应兜底 |
| `incomplete_timeout_max_ms` | int | `1500` | `incomplete` 静音兜底最大等待时长（ms，低完句置信度时等待上限 **`1.5 秒`**）；传 **`0`** 可完全关闭静音兜底（用于纯离线学术集评测） |
| `incomplete_timeout_min_ms` | int | `440` | `incomplete` 静音兜底最小等待下界（ms，高完句置信度 `score >= pref` 时收敛至此值） |
| `incomplete_timeout_pref` | float | `0.55` | 映射到最小等待时长 `440 ms` 的参考完句置信度分数 |
| `incomplete_timeout_gamma` | float | `1.5` | 自适应等待曲线幂指数（`>1` 在低置信度区间提供更平缓的防打断保护平台） |
| `incomplete_timeout_exclude_nonidle` | bool | `true` | 原生 `incomplete` 块计算兜底置信度时采用条件概率 `p_complete / (1 - p_nonidle)`（被静音规则强制转入 `incomplete` 的块自动使用原始 `p_complete`） |
| `post_turn_reset_silence_ms` | int | `800` | 触发 `turn_complete` 后持续静音达到该毫秒数时，服务端自动结束本轮并释放 KV Cache（`0` = 关闭） |
| `idle_reset_silence_ms` | int | `4000` | 未触发 `turn_complete`（如仅咳嗽/噪声/`backchannel`）且持续静音达到该毫秒数时，自动重置本轮 KV Cache（`0` = 关闭） |

### 4.3 典型场景参数预设
- **线上对话默认推荐**：`ws://9.15.87.9:8765/ws?session_id=call-01`（即 `hold_ms=120&incomplete_timeout_max_ms=1500`）
- **生产网关精简下行流量**：`ws://9.15.87.9:8765/ws?session_id=call-01&emit_vad=0&emit_transitions=0`
- **极速抢答模式（更低延迟）**：`ws://9.15.87.9:8765/ws?session_id=call-01&hold_ms=0&incomplete_timeout_max_ms=1200`
- **防打断稳健模式（长思考场景）**：`ws://9.15.87.9:8765/ws?session_id=call-01&hold_ms=240&incomplete_timeout_max_ms=2000`
- **纯模型离线基准复现（关闭静音兜底）**：`ws://9.15.87.9:8765/ws?session_id=eval-01&incomplete_timeout_max_ms=0`

---

## 5. 客户端上行协议（Client → Server）

### 5.1 二进制帧（推荐）
直接发送 `16 kHz` 单声道原始 PCM 字节流（`ArrayBuffer` / `bytes`），无任何自定义包头，开销最低。

### 5.2 JSON 文本控制帧

| `type` | 示例 | 说明 |
| --- | --- | --- |
| `audio` | `{"type":"audio","audio":"<base64>","format":"pcm16"}` | Base64 编码的 PCM 音频块（`format` 可省略，默认取会话配置） |
| `config` | `{"type":"config","hold_ms":120,"incomplete_timeout_max_ms":1500}` | 动态热更新会话配置并重置当前会话，返回 `config_ack` |
| `reset` | `{"type":"reset"}` | 立即清空当前会话的 Silero 状态、音频缓冲与 KV Cache，返回 `reset_ack` |
| `eof` | `{"type":"eof"}` | 音频流结束（别名 `flush`）：冲刷尾部不足一块的音频、结算到期确认窗/兜底计时器并收轮，返回 `eof_ack` |
| `ping` | `{"type":"ping"}` | 心跳保活，服务端立即返回 `{"type":"pong","ts":...}` |

---

## 6. 服务端下行事件（Server → Client，JSON）

模型五态固定顺序：`["idle", "nonidle", "complete", "incomplete", "backchannel"]`
- `idle` (`0`)：静音 / 空闲
- `nonidle` (`1`)：用户正在说话
- `complete` (`2`)：用户语义完整，可以接话
- `incomplete` (`3`)：用户话未说完（停顿 / 思考 / 犹豫），等待或进入自适应静音计时
- `backchannel` (`4`)：用户简短附和词（如“嗯”“对”“好的”），不应打断播报或抢话

### 6.1 `ready`（建连成功立即下发）
```json
{
  "type": "ready",
  "session_id": "stream-01",
  "worker_id": "c5-w0",
  "graph_mode": true,
  "sample_rate": 16000,
  "states": ["idle", "nonidle", "complete", "incomplete", "backchannel"],
  "config": {
    "format": "pcm16",
    "segment_mode": "silero-rounds",
    "round_end": "explicit",
    "finalize_mode": "argmax",
    "hold_ms": 120,
    "incomplete_timeout_max_ms": 1500,
    "max_silent_nonidle_chunks": 1
  }
}
```

### 6.2 `vad`（Silero VAD 边沿 / 轮次起停）
```json
{
  "type": "vad",
  "session_id": "stream-01",
  "frame_end_ms": 160.0,
  "prob": 0.90124,
  "voiced": true,
  "speech_resumed": true,
  "round_started_ms": 0.0,
  "round_ended": false,
  "round_end_reason": null,
  "round_index": 0,
  "ts": 1796980000.12
}
```
> 当 `round_ended: true` 时，`round_end_reason` 可能取值：`post_turn_silence_reset`、`idle_silence_reset`、`incomplete_adaptive_timeout`、`silence_max_timeout`、`silero_silence`、`capacity_reset`、`eof`。

### 6.3 `state`（活动轮次内每 `160 ms` 语音块输出一次）
```json
{
  "type": "state",
  "session_id": "stream-01",
  "round_index": 0,
  "block_index": 9,
  "event_ms": 1480.0,
  "available_ms": 1640.0,
  "audio_clock_ms": 1664.0,
  "last_voiced_ms": 1440.0,
  "raw_state": "complete",
  "raw_state_id": 2,
  "model_raw_state": "complete",
  "model_raw_state_id": 2,
  "silent_coerced": false,
  "consec_silent_chunks": 1,
  "reported_state": "nonidle",
  "reported_state_id": 1,
  "probs": {
    "idle": 0.00412,
    "nonidle": 0.21230,
    "complete": 0.71721,
    "incomplete": 0.06410,
    "backchannel": 0.00227
  },
  "logits": [-4.12, -0.18, 1.04, -1.38, -4.72],
  "audio_codes": [10211, 2091],
  "warmup": false,
  "speaking": false,
  "segment_active": true,
  "pending_deadline_ms": 1760.0,
  "fallback_deadline_ms": null,
  "inference_ms": 24.85,
  "session_p50_infer_ms": 24.60,
  "session_p90_infer_ms": 25.40,
  "graph_mode": true,
  "ts": 1796980001.12
}
```
> **关键字段说明**：
> - `raw_state`：生效的当前块五态裁决；`model_raw_state` 为底层模型未经连续静音防卡死规则干预的原始 argmax（当 `silent_coerced: true` 时表示第 `>=2` 个连续全静音块将粘滞的 `nonidle` 强制收敛到了合法静音状态）；
> - `reported_state`：经 `hold_ms` 平滑后的对外状态（确认窗等待期间暂报 `nonidle`，确认到期后下发 `turn_complete`）；
> - `pending_deadline_ms` / `fallback_deadline_ms`：当前挂起的语义确认窗截止点 / 静音自适应兜底截止点（音频时钟 ms）。

### 6.4 `turn_complete`（最终确认用户说完、触发接话的核心业务事件）

每次用户发声周期内**严格去重，最多只会触发一次** `turn_complete`。通过 `"reason"` 字段区分语义判停与静音超时兜底：

#### (A) 语义完整判停（`reason: "semantic_complete"`）
```json
{
  "type": "turn_complete",
  "reason": "semantic_complete",
  "session_id": "stream-01",
  "round_index": 0,
  "block_index": 9,
  "event_ms": 1480.0,
  "available_ms": 1640.0,
  "deadline_ms": 1760.0,
  "confirmed_ms": 1760.0,
  "hold_ms": 120,
  "last_voiced_ms": 1440.0,
  "candidate_latency_ms": 200.0,
  "judgment_latency_ms": 320.0,
  "last_block_infer_ms": 24.85,
  "round_mean_infer_ms": 24.91,
  "round_p50_infer_ms": 24.80,
  "round_p90_infer_ms": 25.50,
  "round_blocks": 10,
  "ts": 1796980001.24
}
```

#### (B) 静音自适应超时兜底（`reason: "incomplete_adaptive_timeout"` 或 `"silence_max_timeout"`）
```json
{
  "type": "turn_complete",
  "reason": "incomplete_adaptive_timeout",
  "session_id": "stream-01",
  "round_index": 0,
  "block_index": 11,
  "event_ms": 1440.0,
  "available_ms": 1440.0,
  "deadline_ms": 2380.0,
  "confirmed_ms": 2380.0,
  "hold_ms": 120,
  "adaptive_wait_ms": 940.0,
  "trigger_p_complete": 0.2415,
  "exclude_nonidle": true,
  "gamma": 1.5,
  "last_voiced_ms": 1440.0,
  "candidate_latency_ms": 0.0,
  "judgment_latency_ms": 940.0,
  "last_block_infer_ms": 25.10,
  "round_mean_infer_ms": 24.95,
  "round_p50_infer_ms": 24.85,
  "round_p90_infer_ms": 25.60,
  "round_blocks": 12,
  "ts": 1796980001.86
}
```
> **`judgment_latency_ms`**：`confirmed_ms - last_voiced_ms`，即从用户最后一个有声帧结束到确认判停的音频轴判停延迟（加上最后一块的 `last_block_infer_ms` 即为真实物理响应延迟）。

### 6.5 `transition`（状态流与计时器诊断事件，`emit_transitions=true` 时下发）
`kind` 取值：
- `candidate` / `confirm` / `cancel` / `drop` / `suppress`：`complete` 候选确认窗生命周期事件（`posthoc` 模式下 `cancel` 仅取消计时，不回滚 KV）；
- `fallback_arm` / `fallback_cancel`：自适应静音兜底计时器启动（或向更早截止点收紧）/ 取消；
- `kv_reset`：服务端自动清理本轮 KV Cache（`reason` 为 `post_turn_silence_reset`、`idle_silence_reset` 等）。

### 6.6 其他控制响应
- `config_ack`：`{"type":"config_ack","session_id":"...","config":{...}}`
- `reset_ack`：`{"type":"reset_ack","session_id":"...","ts":...}`
- `eof_ack`：`{"type":"eof_ack","session_id":"...","observed_until_ms":4756.0,"ts":...}`
- `pong`：`{"type":"pong","ts":...}`
- `error`：`{"type":"error","message":"..."}`

---

## 7. 客户端接入示例代码

### 7.1 TypeScript / 浏览器多路客户端封装

```ts
export interface VadClientOptions {
  sessionId?: string;
  format?: "pcm16" | "float32";
  holdMs?: number;                 // 默认 120
  incompleteTimeoutMaxMs?: number; // 默认 1500 (传 0 关闭兜底)
  emitVad?: boolean;               // 默认 false
  emitTransitions?: boolean;       // 默认 true (生产网关可设 false)
  onEvent?: (event: any) => void;
  onClose?: (ev: CloseEvent) => void;
}

export class SemanticVadClient {
  private ws: WebSocket | null = null;
  public readonly sessionId: string;
  public readonly url: string;
  private readonly opts: VadClientOptions;

  constructor(wsBaseUrl = "ws://9.15.87.9:8765/ws", opts: VadClientOptions = {}) {
    this.opts = opts;
    this.sessionId = opts.sessionId || `stream-${Math.random().toString(16).slice(2, 8)}`;
    const q = new URLSearchParams({
      session_id: this.sessionId,
      format: opts.format ?? "pcm16",
    });
    if (opts.holdMs !== undefined) q.set("hold_ms", String(opts.holdMs));
    if (opts.incompleteTimeoutMaxMs !== undefined) {
      q.set("incomplete_timeout_max_ms", String(opts.incompleteTimeoutMaxMs));
    }
    if (opts.emitVad !== undefined) q.set("emit_vad", opts.emitVad ? "1" : "0");
    if (opts.emitTransitions !== undefined) {
      q.set("emit_transitions", opts.emitTransitions ? "1" : "0");
    }
    this.url = `${wsBaseUrl}?${q.toString()}`;
  }

  connect(): Promise<any> {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.url);
      ws.binaryType = "arraybuffer";
      this.ws = ws;
      ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        this.opts.onEvent?.(msg);
        if (msg.type === "ready") resolve(msg);
      };
      ws.onerror = reject;
      ws.onclose = (ev) => this.opts.onClose?.(ev);
    });
  }

  /** 发送 16kHz 单声道 PCM16（推荐 320 或 512 samples/包，即 20ms / 32ms） */
  sendPcm16(pcm: Int16Array) {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(pcm.buffer.slice(pcm.byteOffset, pcm.byteOffset + pcm.byteLength));
    }
  }

  updateConfig(cfg: Record<string, any>) {
    this.ws?.send(JSON.stringify({ type: "config", ...cfg }));
  }

  reset() {
    this.ws?.send(JSON.stringify({ type: "reset" }));
  }

  eof() {
    this.ws?.send(JSON.stringify({ type: "eof" }));
  }

  close() {
    this.ws?.close();
  }
}

// 多路并发示例
const clients = await Promise.all(
  ["ch-1", "ch-2", "ch-3", "ch-4"].map(async (id) => {
    const cli = new SemanticVadClient("ws://9.15.87.9:8765/ws", {
      sessionId: id,
      onEvent: (ev) => {
        if (ev.type === "ready") {
          console.log(`[${id}] worker=${ev.worker_id}, graph=${ev.graph_mode}`);
        } else if (ev.type === "turn_complete") {
          console.log(
            `[${id}] 判停触发! reason=${ev.reason}, confirmed_ms=${ev.confirmed_ms}, latency=${ev.judgment_latency_ms}ms`
          );
        }
      },
    });
    await cli.connect();
    return cli;
  })
);
```

### 7.2 Python 异步多路推流客户端示例（含并发收包协程）

```python
import asyncio
import json
import wave
import websockets

WS_URL = "ws://9.15.87.9:8765/ws"


async def stream_wav(session_id: str, wav_path: str, realtime: bool = True):
    with wave.open(wav_path, "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        # 静态文件末尾补 1.6s 静音，确保 hold_ms (120ms) 或最大静音兜底 (1500ms) 有充足音频时钟完成结算
        pcm = w.readframes(w.getnframes()) + b"\x00\x00" * int(16000 * 1.6)

    url = f"{WS_URL}?session_id={session_id}&format=pcm16&emit_transitions=0"
    async with websockets.connect(url, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        print(f"[{session_id}] worker={ready['worker_id']} graph={ready['graph_mode']}")

        async def recv_loop():
            while True:
                ev = json.loads(await ws.recv())
                if ev["type"] == "turn_complete":
                    print(
                        f"[{session_id}] TURN_COMPLETE ({ev['reason']}) "
                        f"@ {ev['confirmed_ms']}ms | judge_lat={ev['judgment_latency_ms']}ms"
                    )
                elif ev["type"] == "eof_ack":
                    break

        recv_task = asyncio.create_task(recv_loop())
        chunk_bytes = 512 * 2  # 32ms @ 16kHz PCM16
        for off in range(0, len(pcm), chunk_bytes):
            await ws.send(pcm[off : off + chunk_bytes])
            if realtime:
                await asyncio.sleep(0.032)
        await ws.send(json.dumps({"type": "eof"}))
        await recv_task


async def main():
    await asyncio.gather(*(stream_wav(f"ch-{i}", f"audio_{i}.wav") for i in range(4)))


if __name__ == "__main__":
    asyncio.run(main())
```

---

## 8. 常见问题与注意事项

1. **推送静态音频文件测试时为什么末尾要补静音？**
   - 真实麦克风通话在用户停口后仍会源源不断发送环境静音帧，驱动服务端音频时钟走完 `120 ms` 确认窗或 `440~1500 ms` 自适应兜底窗；
   - 若离线推送裁剪到人声末尾即停止的 WAV 文件，建议在末尾补 `1.6 秒` 静音帧（或发完后发送 `{"type": "eof"}`），否则音频时钟停留在最后一帧无法推进确认计时。
2. **连续多轮对话需要断开重连或必发 `reset` 吗？**
   - 不需要重连，也不强制发 `reset`。服务端已内置 `post_turn_reset_silence_ms=800` 与 `idle_reset_silence_ms=4000` 自动收轮清 KV 机制；当然若业务侧明确知道机器人已开始播报或发生打断，主动发一次 `{"type": "reset"}` 状态边界最清晰。
3. **单轮最长连续说话时长**：
   - `NPUGraph` StaticCache 预分配 `1024 tokens`（约 **54 秒**完全不间断连续发声）；超出时自动安全重置当前轮，不会断开连接。
4. **跨域（CORS）**：
   - HTTP 接口（`/health`、`/api/demo-wavs`）已配置 `Access-Control-Allow-Origin: *`，WebSocket 支持从任意前端域名/本地端口直连。
