# 部署专用后处理优化方案（Deployment-Only Post-Processing Optimization）

> **定位声明（Scope Notice）**：本文档及 [`deploy/`](../deploy/) 目录下的代码**仅用于线上实时语音交互部署（Production Serving）**，是在不改动 [`soulx_swift/`](../soulx_swift/) 核心训练与离线无修改五态推理（`bf33cca`：`--finalize-mode argmax`）的基础上叠加的**部署专用后处理层**。
>
> 如需在 WebSocket 服务上复现**纯离线学术评测（如 EasyTurn-zh）**，只需在连接参数或 `config` 中传入 `incomplete_timeout_max_ms=0` 即可一键关闭兜底超时，完全回归无修改五态推理 + 产品 `hold`。

---

## 1. 线上推理链路总览

针对 API 五态语义模型（`checkpoint-1370`，`train_v3_api`）在昇腾 910B3（NPUGraph + `StaticCache`，`3 workers/card × 4 slots/worker`）上的实时流式部署，完整后处理由三层组成：

1. **纯语义五态判决 + 产品防抖（Unmodified 5-State `argmax` + Product-Only Hold）**
   - `finalize_mode = "argmax"`：取消旧版 FSM 转移约束和偏置，直接取 5 态原生 argmax；
   - `hold_ms = 240`、`hold_scope = "posthoc"`：检测到 `complete` 后延迟 240 ms 对外确认，期间不回滚或篡改模型 KV cache；
   - `cancel_while_voiced = True`：在 240 ms 确认窗内只要 Silero VAD 仍报告 `voiced=True` 即撤回候选，避免抢话；
   - `round_end = "explicit"`：句中短静音（即使超过 Silero `min_silence_ms=500ms`）**不切段、不清 KV**，保留跨停顿语义上下文。

2. **去 `nonidle` 的置信度自适应 `incomplete` 静音兜底（Confidence-Adaptive Silence Fallback）**
   - **动机**：当模型在真实对话中对个别短句/停顿后收尾句（如“我想吃苹果、香蕉和……橘子。”）未给出 `complete` argmax 而停在 `incomplete` 时，传统客户端只能硬等 3 秒固定静音兜底，交互体感发僵。
   - **有效完成分数（排除 `nonidle`）**：
     $$\text{score} = \min\!\left(1,\; \frac{p_{\text{complete}}}{\max(1 - p_{\text{nonidle}},\; 10^{-6})}\right)$$
     因为线上已有 Silero `voiced=True` 作为“用户仍在发声”的硬取消兜底，在 `voiced=False` 之后残留的 `p_nonidle` 主要是尾音衰减噪声；将其从分母排除后，EasyTurn-zh 上区分漏判 `complete` 与真 `incomplete` 的 AUROC 与同抢话率 Pareto 前沿全面更优。
   - **非线性幂曲线等待时长（以 `last_voiced_ms` 为锚点）**：
     $$T_{\text{wait}} = T_{\max} - (T_{\max} - T_{\min}) \cdot \left(\min\!\left(\frac{\text{score}}{p_{\text{ref}}},\; 1\right)\right)^{\gamma}$$
     默认参数：
     - `incomplete_timeout_max_ms = 2000`（`score = 0` 最长等待 `2.0 s`；设 `0` 关闭）
     - `incomplete_timeout_min_ms = 440`（`40 ms ahead + 160 ms block + 240 ms hold` 的理论下界）
     - `incomplete_timeout_pref = 0.55`（因 `argmax == incomplete` 时数学上恒有 `score <= 0.50`，`p_ref = 0.55` 保证实际最快兜底为 **`648 ms`**，绝不抢跑真正的 `semantic_complete`，且始终大于 Silero `500 ms` 静音门限）
     - `incomplete_timeout_gamma = 1.5`（前缓后急：低置信度真停顿区稳住缓冲，中高置信度漏判区快速收口）
   - **关键防抖与排除规则**：
     - **只收紧、不回退**：停顿期间在连续 `incomplete` 块上锁定最高 `score`（最早 deadline）；静音滑入 `idle` 后保留已锁定 deadline，不被 `p_idle` 稀释；
     - **即时取消**：一旦出现 `voiced=True`、`nonidle` 或语义 `complete`，立即清空待触发倒计时；
     - **严格排除 `backchannel`**：检测到 `backchannel`（“嗯/好的/对”）后的静音**绝不触发兜底**；
     - **纯 `nonidle → idle` 兜底**：未经过 `incomplete` 与 `backchannel` 直接进入 `idle` 时，按 `T_max = 2000 ms` 兜底。

3. **服务端自动 KV Cache 清理（Server-Side Auto KV Cleanup，免客户端 `reset`）**
   - 针对多数实时语音客户端建立长连接后**不主动发送 `{"type": "reset"}`** 的场景，防止机器人回复静音期空转浪费 NPU 算力、防止跨轮历史污染下一轮语义以及触碰 `max_cache_len = 1024`（`340` 块 ≈ `54.4 s`）句中强截断：
   - **规则 1（话轮后静音自动清 KV，`post_turn_reset_silence_ms = 800`）**：
     - 自适应兜底触发 `turn_complete` 时（且 Silero `gate.in_round == False`）**立即**调用 `end_segment()` 清 KV；
     - 语义 `semantic_complete` 确认后，若继续无声满 **`800 ms`**（确保 Silero `min_silence_ms = 500 ms` 已归静，同时给极短 0.8 s 内紧接补话留出上下文），自动调用 `end_segment(reason="post_turn_silence_reset")` 清 KV 并停止推理；
   - **规则 2（长静音保底清 KV，`idle_reset_silence_ms = 4000`）**：
     - 兜底 `backchannel` 或环境杂音触发后长时间无人继续说话的场景：连续静音满 **`4000 ms`** 自动调用 `end_segment(reason="idle_silence_reset")` 清 KV 停推理（**不发 `turn_complete`**）。

---

## 2. EasyTurn-zh 600 条实测数据（AUROC 与同抢话率 Pareto 验证）

在 EasyTurn-zh 全量 **300 条 `incomplete` + 300 条 `complete`**（尾部补 3s 静音，线上 `checkpoint-1370 + argmax + H240 + cwv`）上逐块采集原生 5 态概率并精确回放状态机：

- **基线（关闭兜底 `timeout=0`，含 3s 尾静音内任意语义触发）**：
  - `incomplete` 语义误抢：`95/300`（`31.67%`）；
  - `complete` 语义命中：`286/300`（`95.33%`），漏判：`14/300`（其中 9 条可由静音兜底救回）。
- **区分度（AUROC，区分可救回漏判 `complete` vs 195 条未触发 `incomplete`）**：
  - 原生 5 态 `p_complete`：`0.8699`
  - **去 `nonidle`（`p_complete / (1 - p_nonidle)`）**：**`0.8712`** ↑

### 关键配置实测对比（`T_max = 2000 ms`，去 `nonidle`）

| 配置（`T_min, p_ref, γ`） | `score=0.50` 最快触发 | `incomplete` 新增抢话<br>(`≤1.0s / ≤1.2s / ≤1.5s`) | `complete` 漏判救回<br>(`≤1.0s / ≤1.2s / ≤1.5s`, 共9条) | 救回延迟 P50 / P90 |
| :--- | :---: | :---: | :---: | :---: |
| **`T_min=440, p_ref=0.55, γ=1.5`（线上默认）** | **648 ms** | **`+12 / +24 / +50`** | `2 / 3 / 8` | **`1213 / 1444 ms`** |
| `T_min=600, p_ref=0.55, γ=1.5`（超保守） | 787 ms | `+5 / +17 / +47` | `1 / 3 / 8` | `1294 / 1501 ms` |
| `T_min=440, p_ref=0.50, γ=2.0`（无缝 440ms） | 440 ms | `+17 / +24 / +47` | `3 / 3 / 8` | `1242 / 1486 ms` |
| `T_min=440, p_ref=0.55, γ=2.0` | 711 ms | `+5 / +17 / +38` | `1 / 3 / 8` | `1373 / 1575 ms` |
| 对比：`native p_complete`, `T_min=600, p_ref=0.45, γ=1.5` | 600 ms | `+16 / +28 / +51` | `3 / 5 / 7` | `1180 / 1420 ms` |

---

## 3. 真实 69.56s 四轮连续对话实测（客户端零 `reset`）

在无客户端 `reset` 的单条 WebSocket 长连接上流式回放 69.56s 真实 4 句对话 + 边界用例：

| 用例 / 轮次 | 停顿与兜底过程 | 触发事件 | `judge_lat` | KV 清理与块消耗 |
| :--- | :--- | :--- | :---: | :--- |
| **句1** (`round #0`)：我想吃苹果、香蕉和……橘子 | • `8.54s`（“和”后）：`score=0.1067` → `wait=1867ms`，`8.80s` 开口 `voiced` 取消<br>• `9.50s`（“橘子”后）：`score=0.4072` → `wait=1006ms` | `incomplete_adaptive_timeout` (`10.22s`) | **`1006 ms`**<br>（比 3s 快 2s） | `10.22s` 立即 `kv_reset`（`32` 块） |
| **句2** (`round #1`)：帮我查一下香蕉最近多少钱 | 新开干净 KV | `semantic_complete` (`21.84s`) | **`496 ms`** | `22.66s` 自动 `post_turn_silence_reset`（`24` 块） |
| **句3** (`round #2`)：橘子现在多少钱 | 新开干净 KV | `semantic_complete` (`29.36s`) | **`592 ms`** | `30.18s` 自动 `post_turn_silence_reset`（`12` 块） |
| **句4** (`round #3`)：砂糖橘、蜜橘、还有脐橙的…(1.2s停顿)…产地在哪里 | • 新开干净 KV（彻底无前轮污染）<br>• `52.96s`（“的”后）：`score=0.0953` → `wait=1887ms`，安全扛住 1.2s 停顿，`53.98s` `voiced` 取消 | `semantic_complete` (`55.28s`) | **`560 ms`** | `56.10s` 自动 `post_turn_silence_reset`（`56` 块） |
| **`backchannel_real_001` + 5.5s 静音** | 识别为 `backchannel`，不触发 `turn_complete` | `0` 触发 | — | `5.09s` 自动 `idle_silence_reset` |
| **句1（`incomplete_timeout_max_ms=0`）** | 关闭兜底（离线评测模式） | `0` 触发 | — | — |

整段 69.56s 录音累计仅推理 **`139` 块**（相比不清 KV 节省约 65% 静音期 NPU 算力），且因每轮自动清 KV，句 4 停顿处的误置信分数从跨轮污染时的 `0.3208` 降至干净上下文的 **`0.0953`**，防抢话裕量从 `+160 ms` 提升到 **`+687 ms`**。

---

## 4. 可观测事件与接入字段

- **`turn_complete` 新增字段**：
  - `reason`: `"semantic_complete"` | `"incomplete_adaptive_timeout"` | `"silence_max_timeout"`
  - `trigger_p_complete`: 触发兜底时的有效最高分数（开启 `exclude_nonidle` 时为 `p_complete / (1 - p_nonidle)`）
  - `adaptive_wait_ms`: 实际生效的自适应等待时长（ms）
  - `exclude_nonidle` / `gamma`: 当前会话生效的口径与幂指数
- **`transition` 新增事件**：
  - `kind: "fallback_arm"` / `"fallback_cancel"`：自适应兜底布防与取消
  - `kind: "kv_reset"`：服务端自动清理 KV cache（`reason` 为 `"incomplete_adaptive_timeout"` / `"post_turn_silence_reset"` / `"idle_silence_reset"`）

实现代码见 [`deploy/ws_vad_server.py`](../deploy/ws_vad_server.py) 与 [`deploy/ws_router.py`](../deploy/ws_router.py)。

---

## 5. 线上对齐排查与缺陷修复归档（Troubleshooting & Fixes Archive）

在将 `checkpoint-1370` 部署到昇腾 910B3（9 workers / 36 NPUGraph slots）并与离线 EasyTurn-zh 基线逐条对齐的过程中，共定位并修复了以下 **5 类关键问题**：

### 5.1 `NPUGraphWhisperEncoder` 异步 H2D 拷贝竞态（Commit `b5c943c`）
- **现象**：同一音频打到不同 NPU worker 偶发不同 `audio_codes`；长对话首句 `score` 在部分 worker 上从 `0.4072` 偏移至 `0.2227`，EasyTurn `incomplete` 语义误打断被拖高 11 条（`84/300 → 95/300`）。
- **根因**：`NPUGraphWhisperEncoder.encode_window()` 对非 pinned CPU 梅尔频谱（`[1, 80, 116]` FP32，约 37 KB）调用 `copy_(..., non_blocking=True)` 后立即执行 `graph.replay()`，在昇腾 `torch_npu` 上发生异步 DMA 竞态，静态图读入残缺频谱。
- **修复**：改为同步拷贝 `non_blocking=False` 并在 `encode_window()` / `GraphQwenSlot` 线程入口显式调用 `torch.npu.set_device(self.device)`。
- **验证**：全部 9/9 worker（物理卡 4/5/6）与 CPU Eager / NPU Eager 输出的 `audio_codes` **100% 逐位一致**，单并发均值推理 `23.4 ms`（零耗时回退）。

### 5.2 `process_pcm` 32ms Silero 帧与 160ms 块因果调度顺序漂移（Commit `c6a0830`）
- **现象**：EasyTurn-zh 复测中 9 条正样本确认延迟齐刷刷卡在 `624.0 ms`（仅超 `+600 ms` 窗 `24 ms`，其中 6 条为原生 16 kHz）。
- **根因**：收到 32 ms Silero 帧（如 `42 × 32 = 1344 ms`）时，原代码先调 `stream.accept_vad(obs)` 将 `stream.now_ms` 推进到 `1344 ms`，再推真实可用时刻为 `1320 ms` 的推理块，导致 `_push_one_block` 中 `max(available_ms, ..., stream.now_ms)` 把 `available_ms` 虚增 `+0~31 ms`（均值 ~16 ms、边界样本正好 `+24 ms`）。
- **修复**：严格对齐 [`soulx_swift/rounds.py`](../soulx_swift/rounds.py) 的 `at = min(edge_time, block_time, deadline)` 因果序，在执行 Silero `vad`/`accept_vad` 前先推进所有 `block_avail_ms < next_at_ms` 的就绪块（精确相等时维持 VAD 优先）。
- **验证**：`confirmed [-150, +600]` 接话率再涨 `+1.00 pt`（`86.00% → 87.00%`，`late` 由 `15 → 8`），`confirmed [-150, +800]` 的 `late` 清零（`0`），P50 延迟从 `496 ms` 降至 **`484 ms`**，`FI` 保持 `33.00%` 不变。

### 5.3 Silero VAD 版本偏移对齐（v5 `07b3e9d4` → v6.2.1 `e1122837`）
- **现象**：相同 `checkpoint-1370 + argmax + H240 + cwv` 在 `confirmed [-150, +600]` 窗口下测得 `81.75%`，低于外部 `silero-vad 6.2.1` 基线 `87.25%`。
- **根因**：实测 400 条 EasyTurn 正样本显示，`silero-vad 6.2.1`（SHA256 `e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720`）相比旧版 v5（`07b3e9d4...`）有 235 条终点更晚（仅 3 条更早，P50 `+32 ms`、P90 `+64 ms`）；由于 `H240` 确认延迟紧贴 `+600 ms` 边界，单边 `+32~64 ms` 偏移造成 `+4.25 pt` 指标差。
- **修复**：统一升级服务端与部署包 `models/silero_vad.jit` 至 `6.2.1`（`e1122837f4...`），`confirmed [-150, +600]` 立即从 `81.75%` 提升至 `86.00%`；叠加 5.2 时序修复后达到 **`87.00%`（`348/400`）**，与外部 `87.25%` 仅差 1 条临界样本。

### 5.4 长连接客户端无 `reset` 导致的跨轮 KV 污染与静音空转（Commit `3e2bccb`）
- **现象**：`argmax` 强制 `hold_scope="posthoc"`，`semantic_complete` 确认后轮次不自动关闭；客户端不发 `reset` 时，机器人回复静音期持续空转推理，3 轮即累积 `233/340` 块逼近 `capacity_reset`（54.4 s），且前轮上下文把第 4 句停顿处的误置信分数从 `0.0953` 抬高至 `0.3208`。
- **修复**：新增服务端双规则自动清 KV（兜底触发立即清、`semantic_complete` 后静音 `800 ms` 清、`backchannel`/长静音 `4000 ms` 清），同时保证等待 `SileroStartGate.in_round == False` 避免起段竞争。

### 5.5 旧客户端遗留 `complete_bias=1.25` 参数告警
- **现象**：下游客户端日志提示 `complete_bias` 请求 `1.25` 被服务端忽略、实际生效 `0`。
- **原因与建议**：`checkpoint-1370` 使用无偏置 `finalize_mode="argmax"`，服务端主动将 `complete_bias` 强制归零以防止旧版 FSM 偏置导致抢话率暴涨；客户端移除硬编码的 `complete_bias=1.25` 即可消除告警。

### 全链路对齐指标演进（EasyTurn-zh 800 条，`argmax + H240 + cwv`，`incomplete_timeout_max_ms=0`）

| 里程碑 | `confirmed [-150, +600]` | `early / late / no` | `confirmed [-150, +800]` | 误打断 `FI` | 确认延迟 P50 / P90 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 初始（`silero v5` + 32ms 调度漂移） | `81.75%` (`327/400`) | `22 / 33 / 18` | `89.50%` (`late=2`) | `32.50%` | `528 / 592 ms` |
| 升级 `silero-vad 6.2.1` (`e1122837`) | `86.00%` (`344/400`) | `23 / 15 / 18` | `89.50%` (`late=1`) | `33.00%` | `496 / 560 ms` |
| **修复 `block < 32ms VAD` 因果序（当前）** | **`87.00%`** (`348/400`) | `26 / 8 / 18` | **`89.00%`** (**`late=0`**) | **`33.00%`** | **`484 / 568 ms`** |

