# FDB 决策层评测（Decision-Layer Benchmark）

面向全双工语音助手的**决策层**评测工程。它不生成 TTS、不评 ASR/波形质量，只评模型在每个音频 chunk 上做出的交互决策（是否接管、是否打断、是否等待）以及决策时刻。

工程复用 Full-Duplex-Bench（FDB）v1/v1.5 的四类场景组织，并额外提供一套基于原生状态 label 的指标（接管三分类、抢话率、误打断率、打断时延）。仓库内附带 SoulX-Duplug 0.6B 的流式 WebSocket 服务和一组完整的中文 EasyTurn 评测结果（800 条）。

```
数据（官方标注 / VAD 打标）
   ↓ Manifest JSONL（统一 schema）
StreamingRunner（按 chunk 因果回放）
   ↓ PCM16 chunk
ModelAdapter / WebSocket 模型服务
   ↓ Prediction（原生 label、动作、时间戳）
VirtualAgent 状态机 → 评分 → 报告 / 回放 UI
```

---

## 1. 目录结构

```
src/fdb_decision_eval/        评测核心（Manifest、Runner、Adapter、评分、回放）
  adapters/soulx.py           SoulX WebSocket adapter（含原生五态→动作策略）
  gt/vad.py                   Silero 打标（block / 32ms / 毫秒级）
  scoring/native_metrics.py   接管/抢话/误打断/时延指标
servers/soulx_ws_server.py    SoulX 流式 WebSocket 服务（160ms 帧、KV cache）
servers/offline_reference.py  与上游离线实现逐帧对照的校验脚本
servers/kv_history_check.py   前缀历史（KV cache）有效性验证脚本
scripts/build_easyturn_zh.py  EasyTurn JSON 清单 → 评测 manifest
results/easyturn_zh_800/      中文 EasyTurn 800 条全量结果（含音频）
tests/                        单元测试 + 回放 UI 的 DOM 桩测试
configs/、data_audit.md       FDB 数据审计与配置（历史资料）
```

---

## 2. 安装

核心评测只用标准库，`pip install -e .` 即可。按需安装可选依赖：

```bash
pip install -e '.[vad]'          # Silero 打标：silero-vad, soundfile, torch, torchaudio
pip install -e '.[soulx]'        # WebSocket 客户端：websocket-client
pip install -e '.[server-soulx]' # 本地起 SoulX 服务：torch, transformers, peft, ...
```

运行测试：

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
# 回放 UI 的逻辑回归（需要 Node）：
node tests/ui_dom_test.js results/easyturn_zh_800/out
```

---

## 3. 数据格式（新数据接入）

所有数据统一转成 **Manifest JSONL**：一行一个样本，`audio_path` 指向 **16 kHz 单声道 PCM16 WAV**（SoulX adapter 强制 16k；48k/24k 数据需先重采样，`scripts/build_easyturn_zh.py` 可作为示例）。

### 3.1 必填字段

| 字段 | 说明 |
|---|---|
| `sample_id` | 全局唯一 |
| `audio_path` | 16k 单声道 PCM16 WAV 绝对路径 |
| `sample_rate` / `duration_ms` | 音频参数 |
| `gold_state` | `complete` \| `incomplete` \| `barge_in` \| `user_backchannel` |
| `expected_action` | `TAKE` \| `HOLD` \| `STOP_LISTEN` \| `CONTINUE` |
| `initial_agent_state` | `LISTENING`（complete/incomplete）或 `SPEAKING`（barge_in/backchannel） |
| `event_start_ms` / `event_end_ms` | FDB 场景事件区间（`event_end_ms` 可为 null） |
| `evaluation_start_ms` / `evaluation_end_ms` | 旧 FDB 评分窗口（保留兼容） |
| `source_version` / `source_task` / `source_annotation_path` | 溯源信息 |
| `provenance` | 任意附加信息（原始路径、文本等） |

### 3.2 GT 字段（新指标使用）

| 字段 | 含义 | 来源 |
|---|---|---|
| `gt_complete_ms` | 用户说完、允许接管的时刻 | 官方标注；无标注用 VAD 最后一个语音段结束 |
| `gt_interrupt_ms` | 真实打断起点 | 官方 overlap 起点；无标注用 VAD 第一段语音起点 |
| `gt_backchannel` | `[[start_ms,end_ms], ...]`，可多段 | 官方标注；无标注用 VAD 语音段 |

规则：
- **官方标注优先**：FDB v1 turn-taking 用 `timestamp[0]`；v1.5 user_interruption 用 overlap 的 start/end 作为打断点/接管点；v1.5 backchannel 用 overlap 区间。
- 无标注数据（如 EasyTurn）用 `annotate` 打标。
- `incomplete` **不需要 GT 点**（指标用整条音频窗口）。
- `barge_in` 需要两个点：`gt_interrupt_ms`（打断）和 `gt_complete_ms`（插话说完、可接管）。

示例（省略部分字段）：

```json
{"sample_id":"easyturn_wait_wait_real_10","source_version":"easyturn_testset","source_task":"easyturn_wait","audio_path":"/abs/audio/wait_real_10_tail1000ms.wav","clean_audio_path":null,"sample_rate":16000,"duration_ms":4010,"gold_state":"barge_in","expected_action":"STOP_LISTEN","initial_agent_state":"SPEAKING","event_start_ms":3010,"event_end_ms":4010,"evaluation_start_ms":3010,"evaluation_end_ms":4010,"source_annotation_path":"/abs/wait_test.list","provenance":{"native_label":"wait"},"gt_complete_ms":2396,"gt_interrupt_ms":1034,"gt_backchannel":[]}
```

### 3.3 生成方式

```bash
# 1) 官方数据转换
fdb-decision-eval convert --version v1   --task smooth_turn_taking --root ... --output m.jsonl
fdb-decision-eval convert --version v1.5 --task user_interruption  --root ... --output m.jsonl
fdb-decision-eval convert --version easyturn --root <clip 目录> --output m.jsonl \
  --output-audio-root work/audio --tail-silence-ms 1000

# 2) 给缺 GT 的样本打标（官方标注不会被覆盖）
fdb-decision-eval annotate --manifest m.jsonl --output m_gt.jsonl \
  --vad-mode harmonic --precision sample

# 3) 校验（音频存在、边界、GT 合法、ID 唯一）
fdb-decision-eval validate m_gt.jsonl
```

VAD 打标参数（与 `vad_split_v2.py` 同口径）：

- `--vad-mode block`（默认）：160ms block 内 5 个 32ms 窗口概率最大值 `< 0.35` 判静音；
- `--vad-mode harmonic`：增加"块均值 ≥0.3"约束（去掉拖尾）并对强周期鼻音做补偿（建议用于短附和）；
- `--precision block|window|sample`：输出 160ms / 32ms / 毫秒级时间戳；**需要真实时间点时用 `sample`**。

新增数据集只需写一个转换器（参考 `src/fdb_decision_eval/data/*.py`），产出 `ManifestSample` 列表并 `write_manifest`。

---

## 4. 模型接入

### 4.1 方式 A：实现 `ModelAdapter`（同进程 / HTTP / 离线批处理）

```python
class ModelAdapter(ABC):
    def start_session(self, sample: PublicSample) -> None: ...
    def push_audio(self, chunk: bytes, chunk_start_ms: int, chunk_end_ms: int,
                   agent_state: AgentState) -> None: ...
    def poll_prediction(self, now_ms: int, agent_state: AgentState) -> Prediction | None: ...
    def end_session(self, final_time_ms: int, agent_state: AgentState) -> Prediction | None: ...
    def close(self) -> None: ...
```

`Prediction` 关键字段：

| 字段 | 说明 |
|---|---|
| `predicted_state` / `action` | 映射后的四态与动作 |
| `confidence` | [0,1]，参与阈值/确认策略 |
| `model_timestamp_ms` | 该决策对应的音频时刻（帧结束点）。**强烈建议填**，否则决策会归到收到回包的那个 chunk |
| `audio_available_wall_time_ms` | 该决策所需音频前缀真正可用的墙钟时刻（实时模式使用） |
| `raw_output` | 必须保留原生 label、概率等，便于审计 |

Adapter 只能拿到不透明 `session_id`、采样率、时长、Agent 状态和当前 chunk，**不能读取 GT**。

### 4.2 方式 B：写流式 WebSocket 服务（推荐）

`servers/soulx_ws_server.py` 是参考实现。协议为 JSON 文本帧：

**客户端 → 服务端**

| type | 字段 | 说明 |
|---|---|---|
| `audio` | `session_id`, `audio` (base64 小端 float32), `chunk_start_ms`, `chunk_end_ms`, `client_wall_ms` | 每个 chunk 一条；`client_wall_ms` 是客户端单调时钟，服务端需原样回传对应帧的可用时刻 |
| `end` | `session_id` | 样本结束，服务端补完缓冲帧后回 `done` |
| `reset` | `session_id` | 丢弃该 session 状态 |
| `ping` | `session_id` | 返回 `pong` |

**服务端 → 客户端**

| type | 字段 | 说明 |
|---|---|---|
| `turn_state` | `session_id`, `state{...}` | 每完成一个原生帧返回一条，**按时间顺序** |
| `done` | `session_id`, `frames` | 该 session 所有帧处理完毕 |
| `pong` | `session_id` | 心跳 |

`state` 建议包含：

```json
{
  "frame_start_ms": 160, "frame_end_ms": 320,
  "state": "nonidle",            // 协议名：speak/wait/backchannel/nonidle/idle/blank
  "raw_state": "nonidle",        // 原始训练 label，可选
  "confidence": 1.0,
  "probabilities": {"idle":0.001,"nonidle":0.98,"complete":0.005,"incomplete":0.01,"backchannel":0.004},
  "kv_cache_len": 37,            // 前缀历史长度，便于审计
  "server_inference_ms": 82.3,
  "audio_available_client_wall_ms": 123456.7,  // 回传完成该帧所需前缀的那个 chunk 的 client_wall_ms
  "native_text": ""
}
```

**服务端必须满足的约束**

1. **会话内保留前缀历史**：同一 `session_id` 的所有 chunk 共享模型状态（KV cache / 卷积缓存）；不同样本必须隔离并清零。可在回放里看 `kv_cache_len` 是否单调增长来验证。
2. **输入格式**：16 kHz 单声道 float32（小端）base64；若模型原生帧长不是 chunk 长度（例如 160ms 帧、40ms chunk），服务端负责聚合并按帧返回。
3. **因果性**：返回的 `frame_end_ms` 必须对应真实音频前缀；不要在收到未来音频前输出决策。
4. **只返回模型原生输出**（label/概率），四态和动作的映射放在 Adapter（`SoulXRemoteAdapter.NATIVE_POLICY`，可改）。
5. **不要泄漏 GT**：服务端不应收到 `gold_state`、期望动作或标注时间。
6. `end` 时必须 flush 剩余音频并发送 `done`，否则 trace 会缺帧。

参考实现的核心循环见 `servers/soulx_ws_server.py` 的 `make_handler` / `SoulXSession`；如果公司已有 SoulX 服务，只需保证消息格式一致，改 Adapter 的 `--endpoint` 即可。

---

## 5. 运行评测

```bash
# 启动模型服务（示例）
python servers/soulx_ws_server.py \
  --model-dir /path/SoulX-Duplug-0.6B \
  --source-dir /path/SoulX-Duplug-label \
  --host 0.0.0.0 --port 18765 --device cuda:0 --dtype float32

# 流式评测（离线节奏，记录音频时钟）
fdb-decision-eval run --manifest m_gt.jsonl --adapter soulx \
  --endpoint ws://127.0.0.1:18765/turn --chunk-ms 160 --output outputs/run1

# 实时节奏（额外记录墙上时钟）
fdb-decision-eval run --manifest m_gt.jsonl --adapter soulx \
  --endpoint ws://127.0.0.1:18765/turn --chunk-ms 160 \
  --realtime-playback --output outputs/run1-rt

# 只换 GT / 换指标，不重跑模型
fdb-decision-eval native-score --manifest m_gt_v2.jsonl \
  --trace outputs/run1/prediction_trace.jsonl --output outputs/run1-rescored

# 改阈值重算（默认 150 / 600 / 50，均可用参数覆盖）
fdb-decision-eval native-score --manifest m_gt_v2.jsonl \
  --trace outputs/run1/prediction_trace.jsonl --output outputs/run1-rescored-90 \
  --premature-margin-ms 90 --late-margin-ms 500 --correct-interrupt-guard-ms 0

# 回放
fdb-decision-eval replay --output outputs/run1 --runs-root outputs --host 0.0.0.0 --port 18790
```

回放页顶部可以在**数据集下拉**里切换其他 run（服务端扫描 `--runs-root` 指定的目录，默认是当前 run 的父目录）；`/api/load` 只允许加载这些根目录下的路径，确需任意路径时加 `--allow-any-path`。

常用参数：`--gold-state`（按类别过滤）、`--max-samples`、`--confidence-threshold`、`--confirmation-chunks`、`--gate-decisions-to-evaluation-window`。

### 输出文件

| 文件 | 内容 |
|---|---|
| `prediction_trace.jsonl` | 每帧预测、动作、双时钟、Agent 状态、原生输出 |
| `native_metrics.json` | 新指标汇总（推荐） |
| `native_event_results.csv/jsonl` | 逐样本判定明细 |
| `event_results.csv/jsonl`、`summary.json` | 旧 FDB 四态口径（代理窗口，参考） |
| `run_manifest.json` | 模型、数据、参数、运行来源 |

---

## 6. 指标定义

判断一律读模型**原生 label**（`complete/speak`、`nonidle`），不看映射动作和提交状态。

| 数据 | 指标 | 规则 |
|---|---|---|
| complete + barge_in | 抢话率 / 及时接管率 / 未接管率 | 按首个 complete 点互斥分类：`< t-P` 抢话；`[t-P, t+L]` 及时（`t-P` 归及时）；`> t+L` 或无 complete 未接管。t = `gt_complete_ms` |
| complete + barge_in | 接管时延 | 仅对**及时接管**样本计算：`首个 complete - t`（可负，范围 `[-P, +L]`），汇总 mean / median / p90 |
| incomplete | 抢话率 | `[0, duration]` 内出现任意 complete |
| backchannel | 误打断率 | 任一 `[bc_start, bc_end]` 内出现任意 nonidle（样本级，支持多段） |
| barge_in | 打断时延 | 仅对**正确打断**样本计算：`max(0, 首个 nonidle - gt_interrupt_ms)`；同时输出音频时钟与墙上时钟（离线运行只有音频时钟） |
| barge_in | 正确打断率 | 在 `[gt_interrupt_ms + G, gt_complete_ms]` 内出现过 nonidle 的样本占比 |

阈值变量（`NativeMetricConfig`，默认值与 CLI 参数）：

| 变量 | 默认 | CLI |
|---|---|---|
| `P` 提前容差 | 150ms | `--premature-margin-ms` |
| `L` 迟到容差 | 600ms | `--late-margin-ms` |
| `G` 正确打断滞后保护 | 50ms | `--correct-interrupt-guard-ms` |

阈值会随指标写入 `native_metrics.json` 的 `definitions`（以及 `run` 的 `run_manifest.json`），回放服务读取该文件，改阈值重算后 UI 判定区间自动同步；`replay` 也支持同名参数临时覆盖。

---

## 7. 回放 UI

- 样本下拉 + **只看错例**（错例 = 上述任一指标失败；barge-in 还要求有 nonidle 且落在 `[gt_interrupt + G, gt_complete]` 内），错例前缀 `✗`；
- 泳道：GT 标注、模型原生状态、决策动作、Agent 状态、**指标判定**（上半部判定区间，下半部时延段，竖线为 GT/预测时间点与正确打断窗口起点）；
- 实时运行额外显示墙上时钟：音频播放、服务端推理占用、决策返回、墙钟版判定（含 `真实时延`）；
- 右侧：当前决策、**指标结果**（判定 + GT/预测时间戳 + Δ）、原生输出（关键字段表 + 可折叠完整 JSON）；
- 决策列表含每帧原生状态、动作、提交情况、服务端推理耗时和 `KV` 长度。

---

## 8. 仓库内置全量结果：中文 EasyTurn 800 条

`results/easyturn_zh_800/`

| 内容 | 说明 |
|---|---|
| `manifest.jsonl` / `manifest_gt_ms.jsonl` | 800 条 manifest；GT 为 Silero harmonic + 毫秒精度 |
| `audio/` | 重采样到 16k、末尾 +1s 静音的音频 |
| `out/` | SoulX-Duplex 0.6B、160ms chunk、离线模式的完整 trace 与指标 |

数据构成：complete 300、incomplete 300、backchannel 100、wait→barge_in 100。

最终指标（`out/native_metrics.json`）：

| 指标 | 结果 |
|---|---|
| 接管（n=400） | 抢话 28.75% / 及时 44.00% / 未接管 27.25% |
| — complete (300) | 27.00% / 45.00% / 28.00% |
| — barge_in (100) | 34.00% / 41.00% / 25.00% |
| 接管时延（及时样本 n=176） | mean 139.0ms / median 160ms / p90 247.5ms |
| incomplete 抢话率 (n=300) | 35.00% |
| backchannel 误打断率 (n=100) | 79.00% |
| barge-in 时延（音频，正确打断 n=100） | mean 216.6ms / median 160ms / p90 320ms |
| barge-in 正确打断率（n=100） | 100%（`[gt_interrupt+50ms, gt_complete]` 内都有 nonidle） |

查看回放：

```bash
fdb-decision-eval replay --output results/easyturn_zh_800/out --host 0.0.0.0 --port 18790
```

该结果是离线运行，因此没有墙钟时延；如需墙钟指标，用 `--realtime-playback` 重跑（800 条约 45–50 分钟）。

复现：

```bash
python scripts/build_easyturn_zh.py \
  --dataset-json /path/easy_turn_zh.json --output-root results/easyturn_zh_800_new
fdb-decision-eval annotate --manifest results/easyturn_zh_800_new/manifest.jsonl \
  --output results/easyturn_zh_800_new/manifest_gt_ms.jsonl --vad-mode harmonic --precision sample
fdb-decision-eval run --manifest results/easyturn_zh_800_new/manifest_gt_ms.jsonl \
  --adapter soulx --endpoint ws://127.0.0.1:18765/turn --chunk-ms 160 \
  --output results/easyturn_zh_800_new/out
```

---

## 9. 限制

- EasyTurn 是 clip 级数据，`gt_*` 由 Silero VAD 推导，属于代理 GT；`incomplete` 使用整条音频窗口。
- VAD 打标存在漏检/误检风险：默认 `block` 精度为 160ms 网格；建议短附和数据用 `--vad-mode harmonic --precision sample`。
- 墙钟字段只在 `--realtime-playback` 下记录；离线结果无法反推真实时延。
- 报告必须标记 `evaluation_layer=decision`，不能冒充 FDB 系统级分数。
- `STOP_LISTEN` 时延是动作提交延迟，不是声学停声延迟。
- 模型推理慢于 chunk 产生时会形成队列积压，离线运行的音频时刻不代表真实返回时刻。
