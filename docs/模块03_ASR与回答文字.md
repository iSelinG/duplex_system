# 模块 03：可选 ASR 与回答转写

## 1. 模块定位

ASR 不是语义 VAD 的必需输入。语义 VAD 的标准输入是音频；它可以只接收 PCM、输出逐块五态和模型自己的话轮结果。StreamingStateModel 的标准 woASR 推理路径就是音频状态建模，不要求产生或保存文字。SoulX 则在自己的状态推理内部运行级联 ASR：这份文字是 SoulX 模型私有推理上下文的一部分，不代表所有语义 VAD 都必须接 ASR。

本模块只负责“系统是否需要转写、转写从哪里来、如果要自动回答如何把最终转写交给回答 LLM”。它不负责五态预测、模型端点或音频分块。**状态评测或不自动回答时，ASR/回答转写可以完全不装配；开启自动回答时，必须给回答 LLM 提供文字**，来源可以是状态模型对外提供的真实终稿，也可以是独立 ASR。不能从 `nonidle/complete` 等状态猜出用户说了什么。

本工程的 `StateStep`、模型端点和状态时间轴均不包含转写字段；语义 VAD 不会为了统一接口而保存一份“用户文字”。只有启用自动回答且转写来源实际产出结果时，才产生独立的 `TranscriptEvent`。模型内部为了自身推理保存的内容仍由该模型负责：SoulX 有内部级联 ASR 文本及修订检查点，Streaming 标准 woASR 路径没有这类文本状态。

```mermaid
flowchart LR
  A[音频帧] --> V[语义 VAD：只依赖音频]
  A -.仅当选用独立 ASR.-> X[独立 ASR]
  V --> S[五态与模型原生话轮结果]
  V -.仅当模型原生提供转写.-> N[模型原生终稿]
  X --> T[回答转写]
  N --> T
  S --> E[对话工程]
  T -.启用自动回答时.-> E
  E --> L[回答 LLM]
  classDef audio fill:#DDF3FF,stroke:#2876A8,color:#12364D
  classDef model fill:#E9E4FF,stroke:#7251A8,color:#30204F
  classDef optional fill:#FFF0D6,stroke:#B87D25,color:#52380C
  classDef output fill:#DDF6E9,stroke:#37815A,color:#183D2B
  class A audio
  class V,S model
  class X,N,T optional
  class E,L output
```

图中的 ASR 支路是可选的；只有“自动回答”这一功能要求最终文字。若关闭回答，`T`、`X`、`N` 均可不存在，状态模型仍照常处理音频。

## 2. 两个模型的实际文字路径

| 实现 | 状态推理是否需要 ASR 文字 | 是否有模型内部 ASR | 是否标准输出回答转写 | 系统如何使用 |
|---|---|---|---|---|
| SoulX-Duplug 在线状态服务 | SoulX 自己的状态推理路径会把内部级联 ASR 的增量/修订文字及 EOS 纳入其模型上下文；这是 SoulX 的实现选择 | 有；`TurnModel` 内部级联识别，并在终态或等待分支产生最终识别结果 | 当前本地接入可从 SoulX 服务结果 `speak + text` 读取最终文本 | 回答开启时，已返回的终稿进入 LLM；回答关闭时也不因此改变 SoulX 内部推理需求 |
| StreamingStateModel 标准 woASR Runtime | 不需要；状态序列按音频 token 与历史状态推进 | 没有标准级联/终稿 ASR 调用，也没有相应 ASR PCM 双缓冲 | 没有 | 状态模式直接使用；如要回答，需另外装配外部 ASR 或其他真实转写源 |

因此，不能把“ASR 不是语义 VAD 的必需模块”误读成“SoulX 内部没有 ASR”，也不能因为 SoulX 有内部 ASR 就要求 Streaming 增加 ASR。SoulX 内部级联识别属于模型实现；系统回答所需转写是另一个交接责任，二者在 SoulX 当前实现里可以复用模型服务给出的终稿。

## 3. 当前代码目录、现状与边界

```text
duplex_system/
├── config/
│   ├── profiles/soulx_local.json                 当前选 SoulX，配置回答转写出口
│   ├── profiles/mock_full_duplex.json            当前测试 profile，使用手工文本桩
│   ├── profiles/state_only_mock.json              关闭转写和回答的纯状态测试 profile
│   └── components/asr_*.json                        转写来源的注册配置
└── src/duplex_system/
    ├── components/asr/
    │   ├── soulx_native.py                      读取 SoulX 已返回的最终文本，不再跑识别器
    │   ├── manual_transcript.py                 仅测试使用的手工转写桩
    │   └── no_transcript.py                     纯状态运行的空转写实现
    ├── components/semantic/soulx_local.py          调用 SoulX TurnModel，保存本次调用返回的 text
    ├── domain/messages.py                        TranscriptEvent：可选的转写交接事件
    ├── ports/components.py                        当前 AsrTranscriptPort 定义
    ├── application/audio_pipeline.py             当前每帧调用模型后检查可选转写出口
    └── application/session_application.py        回答启动时读取转写，状态模式可不启用回答
```

代码中的 `asr` / `AsrTranscriptPort` 指可选的 ASR 转写出口，不要求用户键入文字，也不是语义 VAD 的必选模块。手工注入只属于测试用 Mock，不是正常音频交互的输入方式。

**当前实现范围：**运行装配支持 SoulX 原生终稿、测试用手工转写桩和 `NoTranscript` 三种出口。`config/profiles/state_only_mock.json` 选择 `NoTranscript` 并关闭回答；它证明无转写时系统仍可跑通状态及话轮流程。该 profile 使用脚本状态 Mock，不是 Streaming；独立外部 ASR 和真实 Streaming 接入尚未实现。

## 4. 当前交接接口

以下接口是当前代码事实。它解决的是“模型已有最终转写怎样交给回答链”，不是将 ASR 接入语义 VAD。

| 接口/字段 | 当前定义 | 产生者 → 消费者 | 原因与限制 |
|---|---|---|---|
| `AsrTranscriptPort.accept_audio(frame)` | `AudioFrame -> Iterable[TranscriptEvent]` | `AudioPipeline` → 当前转写出口 | SoulX 原生出口检查模型调用后是否有新终稿；`NoTranscript` 返回空序列；独立 ASR 可按帧实现相同接口 |
| `AsrTranscriptPort.current_transcript()` | `() -> str` | 转写出口 → `SessionApplication/ResponsePipeline` | 回答启动时读取最终转写；无转写模式返回空串，且关闭回答时不请求 LLM |
| `TranscriptEvent.text` | UTF-8 转写文本 | ASR/模型转写出口 → 会话 | 回答 LLM 的用户语句；不是音频帧，也不是模型状态 |
| `TranscriptEvent.is_final` | `bool` | 转写出口 → 会话 | 标明是否可用于最终回答；当前 SoulX 服务只在给出最终 `speak + text` 时提交 |
| `TranscriptEvent.source` | 来源名字符串 | 转写出口 → 事件记录 | 区分 SoulX 原生终稿、未来外部 ASR 与测试桩 |
| `TranscriptEvent.audio_end_ms` | 对应音频时间，毫秒 | 转写出口 → 会话 | 把转写和同一会话音频进度关联；不是推理时延 |
| `reset()` | 无参数 | 新话轮/会话边界 → 转写出口 | 清理上一轮终稿，避免污染下一次 LLM 输入；`NoTranscript` 无状态但实现相同端口 |

自动回答的行为约束：只有开启回答且对应用户话轮已提交后，工程才允许发起 LLM；发起前必须确认有最终转写。没有终稿时不得将空串、状态名、占位文案当作 prompt，应等待转写或以明确错误结束本次回答任务。关闭自动回答时不需要实例化转写出口。

## 5. SoulX 逐帧交接时序

```mermaid
sequenceDiagram
  participant A as AudioPipeline
  participant M as SoulX 状态模型
  participant X as SoulXNativeTranscript 转写出口
  participant S as SessionApplication
  participant L as 回答 LLM
  A->>M: 同一 AudioFrame
  M->>M: PCM 缓冲 → WhisperVQ code → Codebook/Projector → 状态 LLM
  M->>M: 内部级联 ASR 与模型 KV 修订（SoulX 私有路径）
  M-->>A: StateStep/服务结果；仅在终态等分支可能带 final text
  A->>X: 检查这次模型调用产生的文本
  X-->>A: 新终稿事件，或空结果
  A->>S: 五态与可选终稿分别交付
  alt 自动回答开启且终稿已就绪
    S->>L: LlmRequest(prompt=final transcript)
  else 状态模式或无最终文本
    S->>S: 不启动回答；不合成文字
  end
```

当前实现的 `SoulXNativeTranscript` 不接收第二份音频、不再调用 Paraformer；`SoulXSemanticTurn` 调用 `TurnModel.process` 后保存 `latest_text`，随后转写出口读取这个值形成系统事件。这样拆分的目的只是让“模型状态记录”和“回答用终稿交接”有独立消费者；SoulX 的级联 ASR 与 KV 检查点仍全部留在 SoulX 自己的进程/会话实例里。

## 6. SoulX 的两份 ASR 音频缓存与 Streaming

这张表解释的是模型私有 ASR 缓冲，不表示本工程必须对所有模型保存 ASR 音频。

| 模型缓存 | 保存内容 | 用途 | 更新与清理 | Streaming 标准 Runtime |
|---|---|---|---|---|
| `cascade_buffer` | 最近约 3.2 秒 PCM | SoulX 级联 ASR 反复识别，生成可修订文本 | 每步追加并截断旧音频；文本修订时可触发状态 LLM KV 回滚/重放 | 不存在：标准状态链不调用级联 ASR |
| `buffer_for_asr` | 当前用户话轮累计 PCM | Complete 或 Incomplete 后静音等待分支的整轮终稿识别 | 轮内累积；满足原生终止分支后识别并随 reset 清空 | 不存在：标准状态链不调用整轮 ASR |
| `past_state` 中的文本/KV 检查点 | 文本增量、对齐修订点、状态 LLM KV | 保持“已识别文字”与“已写入 KV 的上下文”一致 | 文本修订时恢复检查点并重放 | 不存在：没有对应文本修订路径 |

Streaming 没有双 ASR 缓冲的直接原因是标准推理实现不做 ASR，而不是它没有 LLM/TTS。以后若 Streaming 组合外部 ASR，缓存归外部 ASR 实现所有；除非明确要把流式转写作为状态模型条件，否则该 ASR 文本只送回答会话，不进入 Streaming 的状态 token/KV。

## 7. 配置规则、异常与扩展验收

目标配置用独立的 `asr` 选择是否创建转写来源；状态模型配置仍独立选择 SoulX/Streaming 及其原生推理。

| 目标设置 | 语义 | 启动/运行要求 |
|---|---|---|
| `asr.enabled: false` + `response.enabled: false` | 只跑音频状态模型；不保留回答转写 | 必须允许成功启动，语义 VAD 不得因缺少 ASR 失败 |
| `asr.enabled: true, source: model_native` | 从所选模型公开的真实转写出口取终稿，例如当前 SoulX | Streaming 未声明转写能力时，启动校验拒绝此组合 |
| `asr.enabled: true, source: external` | 独立 ASR 处理同一有序音频流 | 必须有已注册实现、明确 final/revision 协议及音频缓存归属；当前未实现 |
| `response.enabled: true` | 用户话轮确认后启动回答 LLM/TTS | 还必须有可用最终转写来源；缺失时启动校验或回答任务失败，不能伪造 prompt |
| 测试手工文本 | 为工程单测构造回答输入 | 只能由测试 profile/测试接口触发，不显示为正常语音输入 |

当前 JSON profile 用 `components.asr` 选择 `asr_none`、SoulX 原生终稿或测试转写桩；profile 的 `response_enabled:false` 让话轮完成时只提交用户轮，不发 `START_LLM`。更显式的 `asr.enabled/source` YAML 格式仍是目标配置，当前加载器不读取 YAML。

| 场景 | 必须验证的结果 |
|---|---|
| 只接 Streaming 状态模型、关闭回答、未装 ASR | 音频正常输出五态和模型端点，不出现 ASR 错误或文本占位值 |
| SoulX 产生终稿并开启回答 | LLM prompt 等于 SoulX 已返回的最终转写；不重复运行识别器 |
| SoulX 没有终稿 | 不以状态名或空串伪造用户话语；不启动自动回答 |
| Streaming + 自动回答、未装独立 ASR | 配置校验明确指出缺少回答转写能力 |
| 外部 ASR 产出修订 | revision 递增、音频范围可追溯；只有 final 才进入最终回答 |
| 关闭 ASR 且关闭回答 | 转写事件不产生，模型音频状态链不受影响 |
