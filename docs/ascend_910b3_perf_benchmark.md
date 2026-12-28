# 单卡 Ascend 910B3 性能评测：乐观口径 vs 真实线上（悲观）口径差异 & wASR 合理性修正说明

本文档用于完整交代单卡 Ascend 910B3（`checkpoint-1370`，160 ms chunk）评测中 **「实验室乐观口径」** 与 **「真实线上保守口径」** 之间的 7 项具体差异，并对此前乐观估算中「wASR 比 woASR 更快」这一不合理假设进行根因纠偏。

![单卡 Ascend 910B3 160ms Chunk 12组对比图（真实线上P90 vs 修正后理想P50）](ascend_910b3_perf_12_numbers.png)

---

## 一、乐观口径 vs 真实线上（悲观）口径：7 项具体上下文差异

| 维度 | 实验室乐观口径（初版 P50） | 真实线上保守口径（P90 / 生产压力） | 典型耗时差距 | 根因与硬件/代码依据 |
| :--- | :--- | :--- | :---: | :--- |
| **1. 统计分位数** | 取 **P50（中位数）** | 取 **P90 / P95** | `+15 ~ +55 ms` | 10 并发下排队呈右偏分布：例如 `NPUGraph` 10 并发实测 P50=`35.7 ms`，而 Mean=`42.3 ms`、P90=`57.1 ms`、P95=`84.9 ms`；`vLLM` 10 并发 P50=`91.3 ms`，而 P90=`132.1 ms`、P95=`161.0 ms`。 |
| **2. 10 并发到达节奏** | 严格 **16 ms 均匀错峰**（`sid × 16 ms`） | **随机抖动 + 多路齐发突发（Burst）** | `+20 ~ +45 ms` | 真实业务多路用户可能在同一帧窗口同时到达。单卡 3-worker 在 10 路齐发时，单个 worker 同时排队 3–4 路，`NPUGraph` 队尾等待 `+45~65 ms`；`vLLM` 齐发时纯 Qwen3 P50 从 `64.6 ms` 跳至 `84.0 ms`（P90 `116.1 ms`）。 |
| **3. 话语长度与上下文** | **4.0 s 短句**（25 块 ≈ `77` token） | **6.4 ~ 10 s 长句**（40~60 块 ≈ `122~182` token） | NPUGraph `~0 ms`<br>**vLLM `+30 ~ +50 ms`** | **对 NPUGraph 无影响**（`StaticCache` 静态图恒定 O(1)）。<br>**对 vLLM 影响极大**：`vllm-ascend 0.13.0` 开启 APC 时强制 `block_size=128`（前 6.72 s 命中率 0%），且默认 `max_cudagraph_capture_size=64`。4.0 s 短句里 80% 步数 `<=64` 命中图优化；而 6.4 s 长句有一半以上步数落在 `65~127` token 区间，**全部跌回 Eager**，单并发 P50 直接从 `34.9 ms` 飙至 `~68 ms`。 |
| **4. 单卡图槽位配置** | 预先给足 **10 个 NPUGraph 槽位**（全员命中静态图） | 若沿用 3 卡集群默认 `--graph-slots 2`（单卡仅 **6 槽**），**4/10 路退化 Eager** | 配置不足时 `+350 ms`（P90 飙至 `447 ms`） | 实测卡 6 活服务（3w×2 槽）压单卡 10 路时，4 路退化 Eager 阻塞 worker 锁导致客户端 P90 飙至 `446.9 ms`。**单卡 10 路部署必须显式设为 `--graph-slots 4`（共 12 槽，多占 ~1.5 GB HBM）** 才能稳在 `~88 ms`。 |
| **5. 通信与路由开销** | **进程内直接调用**（无 WS / 无路由 / 无跨机 RTT） | **真实 WebSocket + `ws_router` 转发 + JSON 序列化** | `+5 ~ +15 ms`（局域网）<br>`+20 ~ +40 ms`（公网） | 进程内脚本省去了 PCM 帧封装、TCP/WS 收发、Least-Connections 路由代理及事件 JSON 编解码。 |
| **6. Silero VAD 计费位置** | 把 1 个 160 ms chunk 内的 **5 帧 32 ms 集中算在同一块**（`4.6~4.8 ms`） | 真实流式下前 4 帧已随 32/64/96/128 ms 到达提前算完，块边界仅算最后 1 帧（`0.9 ms`） | **`-3.7 ms`** *(唯一一处初版反而测偏高)* | 线上实测卡 6 单并发真实 WS 客户端 RTT P50=`25.0 ms` / P90=`25.3 ms`，比脚本集中算 5 帧的 `27.4 ms` 还低约 `2.4 ms`。 |
| **7. wASR 前端与 KV 假设** | ⚠️ **初版存在不合理偏低假设**：把流式 ASR 简化成 `6.5 ms`（且忽略文本回退重算） | **完整流式 ASR 链路**（Fbank + Encoder + Decoder + 标点/ITN + 分词 + 文本修正导致 KV 局部重算 + RPC） | **`+25 ~ +80 ms`**（不含声学出字前瞻 `160~600 ms`） | 见第二节详细拆解与纠偏。 |

---

## 二、为什么之前「乐观图优化下 wASR 比 woASR 快」是不合理的？

在 NPU 图优化下，`wASR` 整体比 `woASR` 快在物理和工程上都不成立。初版 `compute_wasr_estimates()` 出现倒挂有 **3 个具体漏算**：

1. **把完整流式 ASR 错估成了比「纯 Encoder + VQ」还快**
   - `woASR` 的前端 `WhisperVQEncoder` 只做「Mel 特征（2.1 ms）+ 纯 Encoder 前向 + VQ 查表（6.5 ms）」= **`8.65 ms`**，**没有自回归/CTC 解码器、没有 Beam Search、没有标点模型、没有文本分词**。
   - 而 `wASR` 的前端是**完整的流式语音识别系统**（Fbank 特征 `~2 ms` + 流式 Conformer/Paraformer Encoder `~6–10 ms` + CTC/Attention Decoder 解码 `~4–8 ms` + 标点/ITN + BPE 分词 `~2–4 ms`），**即便做到极致 NPU 图优化，单并发计算耗时也在 `14 ~ 22 ms`**，不可能只有 `6.5 ms`（比纯 Encoder 还短）。
2. **忽略了流式 ASR「不稳定尾部改写」对 LLM 静态图的破坏**
   - **`woASR`**：音频码本 token 一旦生成永不修改，每 160 ms 严格追加 3 个定长 token，KV Cache **100% 严格只增不改**，完美适配手写 `step=3` 静态 `NPUGraph`（固定 `14.1 ms`）。
   - **`wASR`**：流式 ASR 在说出新音节时经常修正前 1–3 个字（如「我想吃梨」→「我想吃李子」），一旦前文 token 变化，LLM 的 KV Cache 就必须**回退到差异位置做变长 partial re-prefill**（无法 100% 走死 `step=1` 静态图），或者干脆每块重传整句文本。因此 `wASR` 的 Qwen3 增量步在 NPU 加速下**不会比 `woASR` 的 `14.1 ms` 更低，实际通常持平或略高（`15 ~ 20 ms`）**。
3. **忽略了最大的隐性延迟：流式 ASR 的声学出字前瞻（Lookahead）**
   - `woASR` 的 WhisperVQ 只需 **`40 ms`** 声学前瞻即可稳定输出当前 160 ms 块的音频 token；
   - `wASR` 的流式 ASR 为了保字准率，通常需要 **`160 ~ 600 ms`** 的 chunk/lookahead 缓冲才吐字（哪怕纯算力再快，用户说完话后也要多等这 `160 ~ 600 ms` 才能把完整末字送给 LLM 判断）。

> **唯一局部例外（仅在 `vLLM` 长句下出现）**：在 `vllm-ascend 0.13.0`（`block_size=128` + `max_cudagraph_capture_size=64`）处理 **4~6.7 s 长句**时，`woASR` 的 3-token/块序列很快超过 64 token 导致 vLLM 退化回 Eager（Qwen3 涨到 `54 ms`），而 `wASR` 文本序列短约 3.5×（约 `20~35` token）还能留在 vLLM 的 `<=64` ACLGraph 里（Qwen3 约 `21 ms`）。**这并非 wASR 更高效，而是 `vllm-ascend` 的 `block_size=128` 限制对长序列 `woASR` 惩罚过重**；只要切回手写 `StaticCache + NPUGraph`，`woASR` 在单并发和 10 并发下均**全面快于 `wASR`**。

---

## 三、修正后的物理一致 12 组完整对照表（单卡 Ascend 910B3，160 ms Chunk）

修正 `wASR` 前端（乐观轻量化流式 ASR NPU 优化 `15 ms` / Eager `28 ms`；真实线上完整流式 ASR+解码+标点+RPC `22+10=32 ms` / Eager `35+15=50 ms`）后，两套口径逻辑完全自洽：

| 横坐标（加速方式） | 口径 | ① woASR 单并发（实测） | ② woASR 10 并发（实测） | ③ wASR 单并发（修正预估） | ④ wASR 10 并发（修正预估） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **原生未加速**<br>*(PyTorch Eager, 3w/卡)* | 乐观 P50（错峰/轻量ASR）<br>**真实线上 P90（突发/WS/完整ASR）** | `80.3 ms`<br>**`90 ms`** | `226.0 ms` ⚠️<br>**`315 ms`** ⚠️ | `91 ms`<br>**`115 ms`** | `255 ms` ⚠️<br>**`360 ms`** ⚠️ |
| **NPU 加速**<br>*(StaticCache + NPUGraph, 3w×4槽)* | 乐观 P50（错峰/轻量ASR）<br>**真实线上 P90（突发/WS/完整ASR）** | **`27.4 ms`**<br>**`32 ms`** | **`35.7 ms`**<br>**`88 ms`** ✅ | `34 ms`<br>**`52 ms`** | `52 ms`<br>**`115 ms`** ✅ |
| **vLLM 加速**<br>*(vllm-ascend 0.13.0)* | 乐观 P50（4s短句/错峰）<br>**真实线上 P90（长句/突发/WS）** | `34.9 ms`<br>**`74 ms`** | `91.3 ms`<br>**`172 ms`** ⚠️ | `41 ms`<br>**`64 ms`** *(注)* | `96 ms`<br>**`155 ms`** ⚠️ *(注)* |

> *(注)*：仅在 `vLLM` 悲观长句口径下，因 `vllm-ascend` 的 `>64` token 退化 Eager 对 `woASR`（77~127 tok）打击重于短文本 `wASR`（20~35 tok），出现 `64 ms vs 74 ms` / `155 ms vs 172 ms` 的局部反转；在最优的 **NPU 加速（`StaticCache + NPUGraph`）** 下，**`woASR`（单并发 `32 ms` / 10 并发 `88 ms`）全面且显著优于 `wASR`（单并发 `52 ms` / 10 并发 `115 ms` + 额外 `160~600 ms` ASR 前瞻）**。
