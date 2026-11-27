# 语义 VAD 模型与对外五态后处理

## 1. 输入、模型证据与输出

`components/semantic/soulx_local.py` 处理音频时调用下载的 SoulX `service/model.py::TurnModel.process`。SoulX 自行维护滑窗音频、级联 ASR 缓冲、整轮最终 ASR 缓冲、状态 LLM KV、文本检查点与等待计数；接入层保存每会话运行快照，避免会话间污染。`last_raw_state` 是 LLM 全词表 argmax 的 token，`last_native_state` 是 SoulX 模型内边界重判后的状态；`last_state_scores` 是五个状态 token 重新 softmax 后的候选概率，并非完整词表 logits。在线服务另返回 `idle/nonidle/speak`，其中 `speak` 可能来自 Complete，也可能来自 Incomplete 等待后的静音超时。

接入层将这些信息组为 `StateStep`。该结构表示**模型证据**，不是最终对外状态。公共处理器 `domain/semantic_postprocess.py::SemanticVadPostprocessor.process` 每接收一步返回一个 `SemanticVadOutput`；输出 `state` 仍属于五态，`model_state` 保留进入公共层前的五态。`application/session_application.py::_handle_prediction` 先发布 `semantic_turn.predicted`（模型证据），再发布 `semantic_vad.output`（对外五态），最后将后者交给 `TurnEngine`。浏览器五态轨使用对外事件；原始模型与 SoulX 服务事件留在日志中。

| 输入或输出字段 | 类型 | 产生者与语义 | 缺失时行为 |
|---|---|---|---|
| `StateStep.raw_state` | 字符串 | 模型全词表原始预测 token；Mock 为状态名 | 模型实现必须提供 |
| `StateStep.state` | 五态 | 模型原生解码、约束及边界修正后的状态 | 必需 |
| `StateStep.probabilities` | 状态名→概率 | SoulX 五态候选概率；不包含完整 logits | 可为空；阈值不执行 |
| `StateStep.score_scope` | 字符串 | 当前可比较值 `five_state_candidates` | 其他值视为不可比较 |
| `StateStep.native_details.service_state` | 可选字符串 | SoulX 在线服务结果 `idle/nonidle/speak` | 非 SoulX 模型不使用 |
| `audio_start_ms/audio_end_ms` | 毫秒 | 状态对应的音频区间 | `audio_end_ms` 必需 |
| `observed_at_ms` | 毫秒或空 | 预测实际可用时的音频位置 | 空时使用 `audio_end_ms` |
| `SemanticVadOutput.model_state` | 五态 | 输入的模型原生状态 | 始终保留 |
| `SemanticVadOutput.state` | 五态 | 本服务最终输出 | 必需，且不得变成 `speak/wait` |
| `SemanticVadOutput.reasons` | 字符串列表 | 实际执行或未执行修正的诊断 | 无修正为空 |

## 2. 配置与处理顺序

文件 `config/policies/default_semantic_vad.json` 由 profile 的 `policies.semantic_vad` 引用；启动会话时载入并校验，修改文件后**新建会话**生效。当前不提供在线修改接口。默认值保留 SoulX 服务端点语义，其他新增公共修正均关闭。

| 字段 | 类型、默认 | 开启或非默认值时的作用 | 关闭方式与边界 |
|---|---|---|---|
| `soulx_service_alignment` | bool，`true` | SoulX `speak` 对外转 Complete；服务压制的 Nonidle/Complete 转 Idle | `false` 时直接使用模型原生五态；仅 SoulX 有效 |
| `idle_min_probability` | 0–1，`0` | 弱 Idle 且上一输出 Nonidle 时保持 Nonidle | `0` 关闭；无五态候选概率则不执行 |
| `nonidle_min_probability` | 0–1，`0` | 弱 Nonidle 改为 Idle | `0` 关闭 |
| `complete_min_probability` | 0–1，`0` | 弱 Complete 在上一输出 Nonidle 时退回 Nonidle，否则 Idle | `0` 关闭；SoulX 已确认的 `speak` 不被此阈值否决 |
| `incomplete_min_probability` | 0–1，`0` | 弱 Incomplete 同理退回 Nonidle/Idle | `0` 关闭 |
| `backchannel_min_probability` | 0–1，`0` | 弱 Backchannel 改为 Idle | `0` 关闭 |
| `nonidle_confirm_steps` | 整数 1–5，`1` | 起点连续 N 步 Nonidle 才对外输出 Nonidle；之前输出 Idle | `1` 关闭确认延迟；可能漏掉短语音，须按样本评估 |
| `legal_transition_mode` | `off/hold_previous`，默认 `off` | 发现不在允许转移集合的状态时保持上一输出 | `off` 关闭；候选集合沿用 Streaming 标准解码的简化集合，常规路径不允许 Backchannel，因此打开后可能压掉 SoulX 的 Backchannel；不等于 SoulX 原生训练约束 |

处理顺序固定：① SoulX 服务结果对齐；②按候选五态概率施加阈值；③Nonidle 起点确认；④可选合法转移约束；⑤更新上一最终五态并发布。`speak` 映射的 Complete 不被概率阈值或合法转移约束拦截，因为该服务端点可能由等待超时产生，当前块本身的 Complete 概率并不代表整轮端点可信度。不同修正的 `reasons` 按执行顺序记录。

```mermaid
flowchart TD
  A[StateStep：模型证据] --> B{SoulX 服务对齐开启?}
  B -->|是| C[speak→complete；被服务压制的活动→idle]
  B -->|否| D[保留模型原生五态]
  C --> E[逐状态候选概率阈值]
  D --> E
  E --> F[Nonidle 连续步确认]
  F --> G[可选合法转移约束]
  G --> H[SemanticVadOutput：最终五态、模型五态、原因]
  classDef source fill:#e5edfb,stroke:#456da1
  classDef decision fill:#fff0d8,stroke:#b78738
  classDef result fill:#e1f5e8,stroke:#43845b
  class A source
  class B,C,D,E,F,G decision
  class H result
```

**重要限制**：这些策略只调整对外输出，SoulX 内部 KV 和服务状态机仍按原生预测推进；若打开起点延迟或压低 Complete 后发现后续模型 reset 与输出不一致，诊断会同时显示原生服务结果和最终五态。要改变模型内部历史，必须改模型专属 decoder 并另行测试，不能依赖公共后处理回写。

## 3. SoulX 原生策略与公共层的关系

`config/components/semantic_soulx_local.json` 现有四个布尔值分别开关首个 Nonidle 远场过滤、Complete/Incomplete 边界重判、Incomplete 原生等待和长 Idle 历史清理。它们作用在 SoulX `TurnModel` 内部，会影响模型状态或缓存；不属于公共五态后处理。SoulX 还固定执行 WhisperVQ code→Codebook/Projector、内部级联 ASR 与 KV 文本修订、有效话轮判断、前文回补、最终整轮 ASR、Backchannel 特殊分支和轮次 reset。这些不能因为四个布尔值就被误称为“只有四项策略”。原始代码参考 `code/SoulX-Duplug/SoulX-Duplug-main/service/model.py`。Streaming 目前只有参考代码，尚未接入本工程运行，因此不能在配置或界面标为可用。

## 4. 失败与边界

- 模型返回未知 token：SoulX 接入层报错，不猜测五态。
- 阈值非 0 但无可比五态概率：保留当前状态，记录 `confidence_unavailable`，不把全词表 logits 假装为概率。
- 配置未知字段、非布尔服务开关、超出 0–1 阈值或非法模式：创建会话时拒绝。
- 会话 reset：清空上一对外五态和 Nonidle 确认计数；不跨会话共享后处理状态。
- SoulX `speak` 来自 Incomplete 等待时，当前模型五态可能仍是 Idle；输出 Complete 并注明 `soulx_service_endpoint`，评测时必须区分原生 Complete 与服务超时端点。
- 当前不提供 WebSocket；未来消息应直接序列化 `SemanticVadOutput`，不把 Mock LLM/TTS 状态混入语义 VAD 主消息。
