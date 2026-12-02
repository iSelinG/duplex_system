# 五态轮次判定服务

把 `soulx_swift` 五分类模型 + 后处理包装成常驻服务。输入 16 kHz 单声道 PCM16 音频，输出每 160 ms 一条五态（`idle / nonidle / complete / incomplete / backchannel`）。

**完整设计、JSON 字段、时间语义、批量结果目录、与 `27B_audio_agent-main` 的对接方案，见 [EVALUATION_API.md](EVALUATION_API.md)。**

> 这不是 ASR。它只判断“用户这一轮说完了没有”；需要文字请并行接 ASR。

---

## 文件

```text
serving/
├── server.py             # FastAPI：HTTP batch / NDJSON / WebSocket
├── eval_client.py        # manifest -> 批量结果目录 + summary
├── client_example.py     # batch / file / stream 最小客户端
├── EVALUATION_API.md     # 测评接口设计（详细）
├── README.md
├── requirements-serving.txt
└── web/                  # /demo 浏览器页面
```

---

## 启动

```bash
cd /data/s00930307/2012_training/soulx-woasr-swift-main-refactor
pip install -r serving/requirements-serving.txt

CUDA_VISIBLE_DEVICES=0 python serving/server.py \
  --model /data/s00930307/2012_training/output/light_v1_main5class_1ep/checkpoint-27759 \
  --bias 1.25 \
  --hold-ms 240 \
  --dtype bfloat16 \
  --host 127.0.0.1 \
  --port 8002
```

服务**不内置 API key**。只绑 `127.0.0.1` 时通过 SSH 隧道访问；对外请在网关做 TLS/token/限流。

```bash
ssh -p 22220 -L 18002:127.0.0.1:8002 root@10.44.168.91
# 浏览器：http://127.0.0.1:18002/demo
```

---

## 接口

| 接口 | 输入 | 输出 |
|---|---|---|
| `POST /v1/turn/stream` | multipart WAV | NDJSON：`processing/state/turn/done` |
| `POST /v1/turn` | multipart WAV | 一个 JSON：`states[] + turns[] + summary` |
| `WS /v1/stream_file` | WAV 字节 + `end` | `state/turn/done` |
| `WS /v1/stream` | 16 kHz PCM16 原始字节 | `state/turn/done` |
| `WS /turn` | 27B `SoulXRemoteAdapter` 协议 | `turn_state/done` |
| `GET /v1/config` | — | 模型/policy/时间参数 |
| `GET /healthz` `/readyz` | — | 健康检查 |
| `GET /demo` | — | 浏览器页面（文件流式 + 麦克风） |

### 主输出：每帧 `state`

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
  "probabilities": {"idle": 0.000078, "nonidle": 0.270445, "complete": 0.609457, "incomplete": 0.120009, "backchannel": 0.000012}
}
```

- `frame_start_ms / frame_end_ms`：这一帧的音频区间；
- `decision_ms`：模型看到完整一帧（含 40 ms 前瞻）的时刻；
- `state`：后处理后的五态；`probabilities`：raw softmax；
- 帧级测评优先用 `frame_end_ms`。

### `turn`：合并后的确认信息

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

- `confirmed_ms` 是逻辑确认时间（`deadline_ms`）；
- `emitted_ms` 是服务端实际在哪个 160 ms 帧边界发出；
- 不再输出 candidate/confirm 两行。

### 文件上传

同一台机器：

```bash
python serving/eval_client.py \
  --manifest /path/manifest.jsonl \
  --url http://127.0.0.1:8002 \
  --output results/my_run
```

另一台机器（HTTP NDJSON，推荐）：

```bash
curl -N -sS \
  -F "audio=@/path/clip.wav" \
  "http://<host>:8002/v1/turn/stream?sample_id=clip_001"
```

或批量：

```bash
curl -sS -F "audio=@/path/clip.wav" http://<host>:8002/v1/turn
```

服务不接受服务器路径参数；客户端读文件、发字节。

---

## 批量结果

`eval_client.py` 输出：

```text
results/my_run/
├── run_manifest.json   # endpoint、模型/config、manifest
├── states.jsonl        # 一行一个 state
├── turns.jsonl         # 一行一个 turn
├── samples.jsonl       # 一行一个样本的计数/时延/sha256
└── summary.json        # 汇总统计
```

看结果：

```bash
jq '.summary' results/my_run/summary.json
jq -c 'select(.state=="complete")' results/my_run/turns.jsonl | head
```

更细的字段、指标口径、与 `27B_audio_agent-main` 的 `ModelAdapter` 对接方式，见 [EVALUATION_API.md](EVALUATION_API.md)。

---

## 对接 `27B_audio_agent-main`

服务已经实现兼容 `WS /turn`，不需要改它的 evaluator：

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

也可以先 `pip install -e '.[soulx]'`，再用 `fdb-decision-eval run ...`。

如果 27B 不在 H200 上：

```bash
ssh -p 22220 -L 8002:127.0.0.1:8002 root@10.44.168.91
```

`/turn` 的 `frame_end_ms` 输出为整数，`complete→speak`、`incomplete→wait`；已用真实 `SoulXRemoteAdapter` 和 `run` 命令验证，2 条样本能正常写出 `prediction_trace.jsonl` / `native_metrics.json`。

---

## 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--bias` | `1.25` | complete 类 logit 偏移；必须按 checkpoint/数据标定 |
| `--hold-ms` | 无 preset/config 时 `240` | 确认窗；`0` 表示每帧 immediate |
| `--trailing-ms` | `600` | EOF 补静音；实际取 `max(该值, hold+160ms)` |
| `--max-audio-sec` | `30` | 单文件最长音频 |
| `--max-sessions` | `4` | 并发 WebSocket 数 |
| `--preset` | 无 | `v7` / `soulx_online` / `streaming_rt` 等 |
| `--turn-config` | 无 | `turn_policy.json` |

`--hold-ms 0` 适合纯帧级测评；需要“确认后才算接话”时用 `240/400`，并读 `turn.confirmed_ms`。

---

## 部署与限制

1. **一卡一进程**：模型加载在进程内，uvicorn 只跑一个 worker；多卡用多进程 + 负载均衡。
2. **无内置认证**：只绑 loopback + SSH 隧道；公网必须网关加 TLS/token。
3. **麦克风 secure context**：`http://127.0.0.1` 或 `https://` 可用；`http://10.x.x.x` 会被浏览器拒绝。
4. **VAD 边沿未接入**：`speaking_source="segment"`，`hold_ms` 只做延迟确认，默认不会因重新说话而 `cancel`；需要抢话/撤销时先接 VAD。
5. **不是 ASR**：需要文字请并行跑 ASR，再把 ASR final 与 `turn.confirmed_ms` 融合。
6. **bias 不是通用常数**：v1 checkpoint 的 `1.25` 只是示例，上线前用目标数据扫参。
