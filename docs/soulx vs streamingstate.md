# SoulX-Duplug 与 StreamingStateModel 综合技术对比报告（V10.2：三路径归属与 Runtime 证据版）

> **版本说明**：与《SoulX-Duplug V10》《StreamingStateModel V10》配套。沿用“系统架构 → 音频与参数 → 数据训练 → 在线推理 → 后处理工程”的叙事方式，避免重复两份单模型报告的基础定义。
> 
> **证据口径**：既有代码分析和用户提供的实现核对作为主要依据；原对比稿中已被纠正的 Stage 3 Projector 训练说法、Round Resume 生效性说法均按最新结论修订。不能唯一确认的部署配置标为 **TODO（待确认）**。

## 1. 系统架构与核心技术差异

**比较范围。** SoulX 和 Streaming 的音频离散编码器都保留 GLM-4-Voice WhisperVQ，状态模型都以 Qwen3-0.6B 为核心。主要差别不是是否能流式接收 PCM，而是 **离散音频如何接入 LLM、状态位置是否需要显式 ASR 文本、训练时哪些参数更新、运行时如何把状态 logits 转成合法决策**。

```mermaid
flowchart LR
  subgraph SX["SoulX：运行时音频投影与文本条件"]
    direction TB
    SA["PCM"] --> SV["WhisperVQ"]
    SV --> SC["Codebook + Projector"]
    SC --> SQ["Qwen3 + 文本 / EOS / 状态"]
    SQ --> SR["EOS Gate + Cascade ASR + LCS / KV 修订"]
  end
  subgraph ST["Streaming：音频查表与状态决策"]
    direction TB
    TA["PCM"] --> TV["WhisperVQ"]
    TV --> TE["扩展 Audio Embedding"]
    TE --> TQ["Qwen3：Audio + State"]
    TQ --> TR["FSM + Confidence Correction"]
  end
  classDef soulx fill:#DBEAFE,stroke:#3975BB,color:#17365D
  classDef stream fill:#DCFCE7,stroke:#27965A,color:#14532D
  class SA,SV,SC,SQ,SR soulx
  class TA,TV,TE,TQ,TR stream
```

Streaming 并不是从零训练的另一个语音模型。它以 SoulX-Duplug Final 为重要参数来源，经过 **LoRA Merge** 和 **Projector Folding** 形成 Qwen3-Speech 初始化模型，再针对不使用显式 ASR 文本的状态预测任务进行 Full Fine-tuning。

两种模型共享 GLM WhisperVQ 音频编码器、Qwen3-0.6B 基座和交错式音频—状态序列，但 StreamingStateModel 对 SoulX 的模态接入方式、训练目标和在线状态决策机制进行了重新设计。

| 对比维度       | SoulX-Duplug                                    | StreamingStateModel                           |
| -------------- | ----------------------------------------------- | --------------------------------------------- |
| 音频表示接入   | Codebook Lookup + MLP Projector                 | 预计算 Projector 输出并折叠进 Embedding Table |
| Audio Token    | 通过外部连续向量注入                            | 作为 LLM 原生词表 Token                       |
| 模态映射       | 运行时执行 Projector                            | 运行时直接查 Embedding                        |
| Qwen3 词表大小 | 151936（音频 Code 不直接使用原生 Embedding 行） | 168320（151936 原有行 + 16384 音频行）        |
| ASR 文本       | 状态预测中使用文本监督及文本上下文              | 无，实际部署训练采用 woASR                    |
| 训练框架       | PyTorch Lightning                               | ms-swift 4.1.1                                |
| Audio Token    | 外部 ID + Projector 映射                        | LLM 原生 Embedding 行                         |
| 输入模态       | Audio + ASR Text                                | Audio Only（woASR）                           |
| 状态预测训练   | LoRA；Projector 冻结                            | Full Fine-tuning                              |
| Loss           | 7 项独立加权 CE                                 | Confusion-aware CE + Focal + Transition       |
| 状态解码       | 无显式合法转移约束                              | FSM 合法后继约束                              |
| 低置信度处理   | mistake_len 启发式纠错                          | 状态概率阈值修正                              |
| 上下文恢复     | KV Cache Checkpoint + Rollback                  | Round Snapshot + Resume                       |
| VAD 集成       | 主要依靠语义状态                                | 可选 Silero VAD + 语义状态                    |

可以将两者的演进概括为：

* SoulX：通过显式模态投影和多目标训练，实现音频、文本与对话状态的联合建模。
* Streaming：将模态映射预先折叠到词嵌入层，简化运行时输入，同时针对状态混淆和在线决策增加专门的训练与解码约束。

```mermaid
flowchart TB
    A["SoulX-Duplug"] --> B["音频表示改造"]
    A --> C["任务输入改造"]
    A --> D["训练目标改造"]
    A --> E["在线推理改造"]

    B --> B1["Projector Folding"]
    B1 --> B2["Direct Audio Embedding"]

    C --> C1["移除 ASR Text"]
    C1 --> C2["Audio-only State Prediction"]

    D --> D1["DuplexConfusionCELoss"]
    D1 --> D2["Full Fine-tuning"]

    E --> E1["FSM"]
    E --> E2["Confidence Correction"]
    E --> E3["Round Resume"]

    B2 --> F["StreamingStateModel"]
    C2 --> F
    D2 --> F
    E1 --> F
    E2 --> F
    E3 --> F

```

主要变更：

1. 表示层： 把运行时 Projector 转换成预计算 Audio Embedding。
   SoulX 在运行时通过 `Codebook Lookup + Projector` 将离散 Audio Code映射为 Qwen3 输入向量；Streaming 将所有有效 Audio Code 对应的Projector 输出预计算，写入 `Qwen3 Embedding Table`，将映射结果变成 16,384 行独立 Audio Embedding 参数。
2. 输入层： SoulX 状态预测序列包含 ASR 文本；Streaming woASR 不再输入显式 ASR文本，直接从音频上下文预测状态。Streaming 减少级联 ASR 文本生成和文本处理路径，推理链路更直接
3. 参数层： 将 SoulX 的 LoRA 和 Projector 转换成标准 Qwen3 权重及扩展 Embedding。
4. 训练层： 从多任务加权 CE 转为面向状态混淆的专项 Loss。
5. 推理层： 从 ASR 文本修正机制转为 FSM、置信度修正和轮次恢复。
6. 模型Base：SoulX Stage 3 的 LoRA 增量被合并进 Qwen3 对应权重，Streaming Base不再需要独立 LoRA 分支。
7. Streaming 的 Audio Embedding 虽继承 SoulX Projector输出作为初始化，但后续 Full Fine-tuning 可能改变其表示；Weight Tying还可能使 Audio Embedding 行受到输出侧梯度影响。

## 2. 音频表示、Embedding 与 Weight Tying

两个模型最核心的结构性差异，影响到后续训练和推理。

两者使用相同的 GLM WhisperVQ Encoder 和 VQ Codebook（冻结）将音频转化成离散code，但后续的处理方式不同。

### 2.1 SoulX：运行时 Codebook Lookup + Projector

```mermaid
flowchart LR
    A["PCM Audio"] --> B["GLM WhisperVQ"]
    B --> C["Discrete Audio Code c"]
    C --> D["Codebook Lookup"]
    D --> E["Audio Projector"]
    E --> K["Audio Embedding"]
    K --> L["Qwen3 Transformer"]
```

SoulX 保留了独立的音频模态映射模块，即Component（Audio Projector），音频输入路径可以被概括为

```
PCM Audio
--[GLM WhisperVQ Encoder]-->Discrete Audio Code
--[Codebook Lookup]-->1280-dim Vector
--[Audio Projector]-->1024-dim Audio Embedding
->[Qwen3 Transformer]
```

$z_c = P(C[c])$

其中：

* `c`：GLM 输出的离散 Audio Code。
* `C[c]`：从 GLM Codebook 查询的 1280 维向量。
* `P`：三层 MLP Projector。
* `z_c`：映射到 Qwen3 隐藏空间的 1024 维向量。

Projector 结构（中间采用ReLU激活）：

```
1280 → 2048 → 2048 → 1024
```

音频 Token 并不直接使用 Qwen3 的 embed_tokens 查表结果，而是在 forward 阶段通过独立的 Projector 转换成连续向量，再与文本 Embedding 组合为 inputs_embeds。

这一设计的特点：

1. Audio Codebook 与 LLM Embedding Table 相互独立。
2. 模态映射过程在推理时执行。
3. Projector 可以独立训练和更新。
4. LLM 不需要为全部音频 Code 在词表中额外分配 Embedding 行。

### 2.2 StreamingStateModel：Projector Folding into Embedding Table

```mermaid
flowchart LR
    A["PCM Audio"] --> B["GLM WhisperVQ"]
    B --> C["Discrete Audio Code c"]
    C --> D["Audio Token ID = 151936 + c"]
    D --> E["Qwen3 Embedding Table"]
    E --> F["1024-dim Audio Embedding"]
    F --> G["Qwen3 Transformer"]


```

Streaming 的关键变化是将原先独立的模态映射关系预先写入 LLM 的 Embedding Table。

其映射关系为：

```
E[151936 + c] ≈ P(C[c])
```

这里的关系表达的是 Projector 输出预计算并写入对应 Embedding 行的映射。若后续全参训练继续更新 Embedding Table，则最终参数不必与原始 Projector 输出严格相等。

原本 SoulX 的运行时计算：

```
c → C[c] → P(C[c])
```

被替换为：

```
c → ID(151936 + c) → E[ID]
```

因此 Streaming 不再需要：

* 运行时 Codebook Lookup。
* 独立的 Audio Projector。
* 将音频向量单独拼入 inputs_embeds 的逻辑。

音频 Token 现在成为 Qwen3 词表中的真实 Token。

### 2.3 参数来源：保留原词表，新增音频行

Streaming 初始化不是把 Codebook 和 Projector 的权重矩阵直接拼接，而是离线执行 **Projector Forward**：依次将 GLM Codebook 的 16384 个向量送入 SoulX Projector，计算 `16384 × 1024` 个输出值，再写入新增音频行。LoRA Merge 是另一项独立转换：把 SoulX Stage 3 的低秩增量合并到 Qwen3 主干。

```mermaid
flowchart TB
  SX["SoulX Qwen3 Embedding<br/>151936 × 1024"] --> OLD["保留原 151936 行"]
  C["GLM Audio Codebook<br/>16384 × 1280"] --> P["SoulX Projector Forward<br/>1280 → 2048 → 2048 → 1024"]
  P --> AUDIO["预计算 Audio Embedding<br/>16384 × 1024"]
  OLD --> CAT["拼接：Streaming Embedding<br/>168320 × 1024"]
  AUDIO --> CAT
  CAT --> TIE["共享 LM Head：168320 类"]
  classDef old fill:#DBEAFE,stroke:#3975BB,color:#17365D
  classDef audio fill:#DCFCE7,stroke:#27965A,color:#14532D
  classDef shared fill:#EDE9FE,stroke:#8064A2,color:#44315D
  class SX,OLD old
  class C,P,AUDIO audio
  class CAT,TIE shared
```

| 结构                    | SoulX                    | Streaming                                |
| ----------------------- | ------------------------ | ---------------------------------------- |
| Qwen3 原有 Embedding    | `151936 × 1024`          | 原有 `151936 × 1024` 行继承              |
| 音频 Codebook           | `16384 × 1280`，冻结     | 用于初始化；在线编码器仍有量化 Codebook  |
| Projector               | 运行时三层 MLP           | 仅转换时执行预计算，在线状态模型不再调用 |
| 原生 Audio Embedding 行 | 不需要                   | 新增 `16384 × 1024`                      |
| LM Head 输出维度        | 151936                   | 168320                                   |
| 输入/输出 Weight Tying  | 文本与状态词表共享       | 文本、状态与新增音频行共同共享           |
| Audio ID                | SoulX 内部自定义音频分支 | `151936 + c`，`c=0～16383`               |

初始化数值验证中，预计算 Audio Embedding 与 `Projector(Codebook)` 的均方误差约为 **$7.6\times10^{-14}$**，最小余弦相似度约 **0.99999964**，最大绝对误差约 **$8.1\times10^{-6}$**。这验证的是初始化的**音频向量等价**，不代表 Streaming 完成全参训练后仍等于 SoulX Projector 输出，也不代表两个模型整体预测相同。

Weight Tying 使两者具有不同的梯度结构：SoulX 的音频表示由冻结 Codebook 和可训练/冻结 Projector 决定；Streaming 的音频 Embedding 行本身属于共享词表矩阵，在 Full Fine-tuning 时既受输入侧梯度影响，也可能通过输出侧全词表 Softmax 更新。**音频 Token 目标位置不计 CE，并不等于音频 Embedding 行冻结。**

## 3. 输入序列与训练数据构造差异

这部分将 **输入序列变化与训练数据监督目标放在同一章**：因为移除 ASR 文本不仅是运行时少一个模块，也会改变模型训练时状态 Token 的条件分布。

```mermaid
flowchart TB
  subgraph SOUL["SoulX Stage 3：每块交错监督"]
    direction LR
    S1["两枚 Audio Code"] --> S2["增量 ASR Text"]
    S2 --> S3["块级 EOS"]
    S3 --> S4["State"]
  end
  subgraph STREAM["Streaming woASR：每块交错监督"]
    direction LR
    T1["两枚 glm_audio Token"] --> T2["State"]
  end
  classDef a fill:#DBEAFE,stroke:#3975BB,color:#17365D
  classDef b fill:#DCFCE7,stroke:#27965A,color:#14532D
  class S1,S2,S3,S4 a
  class T1,T2 b
```

SoulX 的增量文本来自外部 Cascade ASR 与历史文本的比较；ASR 本身并不需要按 160 ms 输出一个完整词句。SoulX 每个状态步以 160 ms 音频 Chunk 为时间基准，文本片段只在被观察到更新的块上插入，`delta_text` 可以为空。Streaming woASR 不使用该文本条件，状态监督直接跟在两枚音频 Token 之后。

两个模型的数据组织形式相似，但由于 Audio Token 接入方式和 ASR 监督策略不同，数据生产流水线存在实质区别。

### 3.1 音频 Token 化

两者均使用 GLM WhisperVQ Encoder，关键参数保持一致：

| 参数                 | SoulX  | Streaming |
| -------------------- | ------ | --------- |
| Sample Rate          | 16 kHz | 16 kHz    |
| Chunk Size           | 160 ms | 160 ms    |
| Audio Token Duration | 80 ms  | 80 ms     |
| Tokens per Chunk     | 2      | 2         |
| Historical Context   | 960 ms | 960 ms    |
| Look-ahead           | 40 ms  | 40 ms     |
| Codebook Size        | 16384  | 16384     |

区别在于 Token 生成后的处理：

* SoulX：保存 audio_x，训练时通过 Codebook 和 Projector 转换。
* Streaming：保存 glm_audio_x，直接对应 Qwen3 Embedding Table 中的行。

因此，两个项目的 `.token` 文件和序列数据不能直接混用。

### 3.2 训练数据格式

SoulX：

```
<|task_duplex_predict|><|punctuation_off|>
<|audio_5966|><|audio_6960|>
ASR_TEXT
<|end_of_sentence|>
<|user_nonidle|>
```

Streaming woASR：

```
<|task_duplex_predict|><|punctuation_off|>
<|glm_audio_5966|><|glm_audio_6960|>
<|user_nonidle|>
```

Streaming wasR：

```
<|task_duplex_predict|><|punctuation_off|>
<|glm_audio_5966|><|glm_audio_6960|>
ASR_TEXT
<|end_of_sentence|>
<|user_nonidle|>
```

实际部署权重对应的是 woASR 训练数据。

### 3.3 数据处理流程对比

SoulX 数据流水线

Streaming 数据流水线

需要特别关注的两个数据一致性问题：

1. Streaming 的 `s2token_glm.py` 最后一块音频会进行零填充，最多影响末尾两个 Audio Token；线上 `runtime/infer.py` 不采用完全相同的补零方式。训练与推理的末尾分布存在轻微差异。
2. 训练和推理必须使用同一份 GLM Encoder 权重，否则即使 Audio Token ID 相同，其语义对应的 Codebook 含义也可能不同。

## 4. 训练框架、参数继承与更新策略

这是两种模型在工程实现上的另一项重大区别。

### 4.1 SoulX：PyTorch Lightning

**训练框架必须与训练阶段区分。** SoulX 使用 PyTorch Lightning 组织三阶段训练。Stage 1 以整段音频 Code 为条件预测完整 ASR 文本，Stage 2 将音频与增量文本组织为流式 Chunk 序列并监督文本/EOS，Stage 3 在音频、文本、EOS 的基础上训练五类用户状态。**Stage 1/2 全参数更新 Qwen3 + Projector；Stage 3 冻结 Qwen3 基座与 Projector，仅更新 LoRA。** WhisperVQ 编码器始终冻结。

SoulX 使用自定义 LightningModule 和 DataModule。

训练过程由项目自己管理：

* 模型初始化和多阶段权重加载。
* Dataset 与 Collator。
* 多目标 Loss 计算。
* LoRA 注入。
* DDP。
* Checkpoint。
* 模型导出。

状态预测阶段的训练策略是：

```
θ_train = { θ_LoRA }
```

**Stage 3 中 Qwen3 基座与 Projector 均冻结，仅 Qwen3 LoRA 参数参与训练**；Stage 1/2 则全参数更新 Qwen3 与 Projector。

代表性配置：

| 参数                  | SoulX             |
| --------------------- | ----------------- |
| Framework             | PyTorch Lightning |
| Tuner                 | LoRA              |
| Rank                  | 32                |
| Alpha                 | 64                |
| Learning Rate         | 1e-4              |
| Batch Size            | 1                 |
| Gradient Accumulation | 72                |
| GPU                   | 8                 |
| Max Length            | 1500              |
| Precision             | 16-mixed          |

### 4.2 Streaming：ms-swift

Streaming 不再沿用 SoulX 的 Lightning 训练体系，而是使用 ms-swift 4.1.1。

核心训练入口：

```
swift pt
```

训练主体使用标准 Qwen3 Causal LM，由 Swift 封装 HuggingFace Trainer 完成训练。

自定义功能主要通过两个插件实现：

* `swift_duplex_confusion_loss.py`
* `swift_duplex_metrics.py`

实际训练采用：

```
--tuner_type full
--loss_type duplex_confusion_ce
```

即全参微调，而不是 LoRA。

### 4.3 训练参数对比

| 参数                  | SoulX                    | Streaming                    |
| --------------------- | ------------------------ | ---------------------------- |
| Framework             | Lightning                | ms-swift                     |
| Model                 | Qwen3-0.6B               | Qwen3-0.6B-Speech-swift      |
| Tuner                 | LoRA                     | Full                         |
| Learning Rate         | 1e-4                     | 1e-5                         |
| Batch Size            | 1                        | 4                            |
| Gradient Accumulation | 72                       | 2                            |
| Max Length            | 1500                     | 2048                         |
| Precision             | 16-mixed                 | BF16                         |
| Optimizer             | AdamW                    | Swift/HF Trainer 默认配置    |
| Scheduler             | 自定义 WarmupAnnealSteps | Warmup Ratio 0.05            |
| Checkpoint Selection  | val_acc                  | complete/incomplete accuracy |

Streaming 实际训练记录显示：

* Global Step：98,000。
* Epoch 设置：2。
* 实际提前结束：约 0.55 Epoch。
* Best Metric：`eval_token_state_user_complete_incomplete_acc`。
* 最终记录的 State Accuracy：0.9591。

需要注意，部署版本记录的 `best_98000` 与 Trainer 记录的 `checkpoint-46000` 存在不一致，正式实验应先确认实际加载的 checkpoint。

### 4.4 三阶段训练与单阶段训练的区别

这里需要区分 SoulX 论文中的三阶段训练与 Streaming 的实际状态预测训练。

SoulX：

Streaming：

差异：

| 维度               | SoulX                | Streaming          |
| ------------------ | -------------------- | ------------------ |
| ASR 预训练         | Stage 1              | 当前训练仓库没有   |
| Streaming ASR 适配 | Stage 2              | 当前训练仓库没有   |
| 状态预测           | Stage 3              | 单阶段训练         |
| 状态训练方式       | LoRA；Projector 冻结 | Full Fine-tuning   |
| ASR 能力保留       | 分阶段迁移           | 依赖初始化模型能力 |

Streaming 的转换基座来源于 SoulX Final 的已合并权重，因此继承了其前序训练所形成的初始化能力；但后续 woASR Full Fine-tuning 对实际 ASR 能力保留程度的影响，不能仅凭权重继承推断，需要单独实验。

## 5. Loss 设计：从七项多目标监督到混淆感知优化

这是两个模型最值得进行实验比较的部分。

### 5.1 SoulX：七项加权 CE

SoulX 在同一个 Causal LM 输出上构造七种监督目标：

```
L_SX = Σ(k=1..7) λ_k · L_k
```

其中：

| Loss           | 权重  |
| -------------- | ----- |
| Text CE        | 0.45  |
| EOS CE         | 0.08  |
| Idle CE        | 0.08  |
| Nonidle CE     | 0.09  |
| Complete CE    | 0.24  |
| Incomplete CE  | 0.13  |
| Backchannel CE | 0.006 |

每个 Loss 都使用相同的模型 logits，但通过不同 Label Mask 提取对应监督位置。

例如：

```
L_complete = CE(z_(t-1), y_t^complete)
```

这种方式的优势在于能够明确控制不同预测目标的训练贡献。

尤其是 Text、EOS 和 State 三类监督可以分别调整。

但它的局限是：状态类别的权重调整主要依赖人为配置，未直接针对 complete 与 incomplete 的预测混淆建立专门的动态惩罚。

### 5.2 Streaming：DuplexConfusionCELoss

Streaming 将多项状态监督整合到一个 CE 框架中。

基础 Loss：

```
L_CE = ( Σ_i w_i · CE_i ) / ( Σ_i 1(y_i ≠ -100, w_i > 0) )
```

其中：

```
w_i = w_class(y_i) × w_confusion(y_i, ŷ_i)
```

第一部分：类别权重

| 类别            | 基础权重 |
| --------------- | -------- |
| Complete        | 4.0      |
| Incomplete      | 4.0      |
| 其他状态        | 1.0      |
| 普通文本        | 1.0      |
| GLM Audio Token | 0        |

这意味着模型重点优化 complete 和 incomplete 的状态识别。

第二部分：混淆放大

对于 gold 和 prediction 均属于状态类别，且两者不一致的情况：

| 混淆类型                               | 额外权重 |
| -------------------------------------- | -------- |
| Complete → Incomplete                  | 4.0      |
| Incomplete → Complete                  | 4.0      |
| Complete / Incomplete → Backchannel    | 1.0      |
| Complete / Incomplete → Idle / Nonidle | 0.9      |
| 其他                                   | 1.0      |

它直接强化了最关键的 Complete / Incomplete 区分。

第三部分：Focal Loss

```
L_focal = (1/N) · Σ_i (1 - p_(t,i))^2 · CE_i
```

其中：

```
γ = 2
```

该项只作用于 complete 和 incomplete 监督位置。

其作用是进一步增加困难样本的训练贡献。

第四部分：Transition Loss

在 legacy FSM 模式下，对不合法的状态转移进行概率惩罚。

例如，complete / incomplete 被视为 confirm 状态，只应在 nonidle 后出现。

定义：

```
L_trans = (1/N) · Σ_t Σ(s ∈ Confirm) p_t(s)
```

对于前一状态不是 nonidle 的位置，惩罚当前预测 confirm 的概率。

### 5.3 最终 Loss

```
L_Streaming = L_CE + 0.25 · L_focal + 0.1 · L_trans
```

其中 Margin Loss 虽然在代码中保留，但：

```
λ_margin = 0
```

当前没有启用。

### 5.4 两种 Loss 的本质区别

| 维度       | SoulX            | Streaming                        |
| ---------- | ---------------- | -------------------------------- |
| Loss 组织  | 7 项独立 CE      | 统一加权 CE                      |
| 类别平衡   | 手动调整各项权重 | Complete / Incomplete 基础权重 4 |
| 混淆处理   | 间接依赖类别权重 | 显式混淆矩阵放大                 |
| 困难样本   | 无专门 Focal 项  | Focal Loss                       |
| 状态转移   | 不直接约束       | Transition Loss                  |
| 文本监督   | 单独 Text CE     | woASR 不监督文本                 |
| 音频 Token | 不作为训练目标   | 权重设为 0                       |

SoulX 的 Loss 设计偏向多任务联合学习；Streaming 的 Loss 设计更偏向特定状态决策错误的定向优化

Streaming 的 Loss 强化了 complete/incomplete 的区分，也可能使模型更关注端点决策，而牺牲其他状态的泛化表现。

另外，当前代码存在一个值得修正的实现问题：Loss 使用 legacy FSM，而 Metrics 使用 ENDPOINT_DELAY FSM。训练约束和评估合法转移的口径并不完全一致。

## 6. 在线推理：ASR 条件维护与 Audio-only 自回归状态预测

**两条链路都以 Qwen3 的因果自回归建模为基础**，但一个状态步的服务调用并不相同。SoulX 每块先做一次 Qwen3 前向，取最后位置预测的下一个 Token 与块级 EOS 比较；若不是 EOS，则调用外部 Cascade ASR，获得 3.2 s 滚动窗口的完整识别文本，再通过 LCS/前缀差分得到增量或修订；之后输入增量文本和 EOS 做第二次 Qwen3 前向，取状态 logits。若出现历史文本修订，可能触发 KV Checkpoint 恢复与重放。Streaming woASR 则直接从本块音频和历史状态预测状态，随后执行 FSM 与置信度修正。

```mermaid
sequenceDiagram
  autonumber
  participant A as PCM / WhisperVQ
  participant S as SoulX Qwen3
  participant R as Cascade ASR
  participant L as LCS / Text Revision
  participant T as Streaming Qwen3
  participant F as FSM / Confidence
  A->>S: 本块两枚音频向量 + 历史 KV
  S-->>S: 第一次前向，预测下一 Token
  opt 预测非块级 EOS
    S->>R: 最近最多 3.2 s 滚动音频
    R-->>L: 当前完整识别文本
    L-->>S: delta_text 或历史修订
    opt 历史文本修订
      S->>S: KV Checkpoint 回滚并重放修订文本
    end
  end
  S->>S: 第二次前向，文本增量 + EOS
  S-->>S: 预测用户状态
  A->>T: 本块两枚 Audio Token + 历史状态 KV
  T-->>F: 一次增量状态预测 logits
  F->>F: 合法后继 + 条件概率修正
```

| 对比点           | SoulX                                             | Streaming woASR                                 |
| ---------------- | ------------------------------------------------- | ----------------------------------------------- |
| 单块主要前向     | 常规无文本修订路径：两次 Qwen3 前向               | 直接状态预测；无需 EOS Gate 分支                |
| 是否调用外部 ASR | EOS Gate 预测非 EOS 时调用                        | 状态主路径不调用                                |
| ASR 音频窗口     | `cascade_buffer` 最近最多 3.2 s                   | 无对应文本引导缓存                              |
| 文本增量         | 当前识别结果与历史识别结果比较，得到 `delta_text` | 无                                              |
| 历史修订         | 可回滚已输入的文本相关 KV 并重放                  | 无 ASR 文本修订路径                             |
| 状态输出         | Qwen3 状态 logits + 服务启发式后处理              | Qwen3 状态 logits + FSM + Confidence Correction |

**特别区分**：SoulX 的 `buffer_for_asr` 是**整轮音频缓存**，用于话轮结束后最终 ASR 与回答系统文本输入；它不是另一个 3.2 s 在线窗口。SoulX 在线识别的 LCS 是**文本对齐与增量维护**，不是把 ASR 时间戳硬对齐到每 160 ms 的模型状态步。

两者的推理差异不仅是有没有 ASR，而是模型输出之后的处理机制不同。

### 6.1 SoulX：ASR 引导 + KV Rollback

SoulX 的推理是一个带有 ASR 反馈的循环。

核心机制：

1. Qwen3 判断当前是否存在文本生成需求。
2. 根据条件调用外部 ASR。
3. 将 ASR 结果与历史文本进行对齐。
4. 如果文本发生变化，则回滚 KV Cache。
5. 使用修正后的文本上下文重新推理状态。

其中，ASR 不是音频前端，而是为状态预测提供文本上下文。

SoulX 的 KV Rollback 解决的是一个实际问题：流式 ASR 可能修正之前已经输出的文本，如果不回滚，错误的文本会持续影响后续状态预测。

### 6.2 Streaming：纯 Audio Token + 状态约束

Streaming 不需要运行时级联 ASR。

它直接使用 Audio Token 和历史状态完成预测。

预测后通过合法状态约束：

```
ŝ_t = argmax(s ∈ A(s_(t-1))) P(s | x_(≤t))
```

其中 `A(s_(t-1))` 表示当前历史状态允许的下一状态集合。

这意味着模型虽然输出完整状态词表的 logits，但真正参与最终决策的只有合法后继状态。

### 6.3 状态约束与低置信度修正

Streaming 的主要后处理规则：

| 前一状态    | 允许的下一状态                  |
| ----------- | ------------------------------- |
| None        | Idle / Nonidle                  |
| Idle        | Idle / Nonidle                  |
| Nonidle     | Nonidle / Complete / Incomplete |
| Complete    | Idle / Nonidle                  |
| Incomplete  | Idle / Nonidle                  |
| Backchannel | Idle / Nonidle                  |

另外有两项硬编码置信度规则：

* 如果当前预测 idle，但还没有开始说话，且 `P(idle) ≤ 0.75`，改为 nonidle。
* 如果当前预测 complete，但仍处于说话阶段，且 `P(complete) ≤ 0.5`，改为 nonidle。

这里的概率是在合法状态集合内重新 Softmax 得到的条件概率。

### 6.4 Round Resume

Streaming 还有一个很值得关注的在线机制。

当模型已经输出 complete，但在 1 秒内重新收到音频时：

1. 恢复上一轮的 KV Snapshot。
2. 将上一轮最后的 complete 改成 incomplete。
3. 继续处理新音频。

这实际上是对过早提交的语义端点进行撤销。

SoulX 的 KV Rollback 和 Streaming 的 Round Resume 虽然都使用 KV Cache，但目的不同：

| 机制     | SoulX                  | Streaming                   |
| -------- | ---------------------- | --------------------------- |
| 回滚对象 | ASR 文本上下文         | 整轮状态预测上下文          |
| 触发条件 | ASR 文本修正           | Complete 后短时间重新来音频 |
| 主要目的 | 修复错误文本污染       | 撤销过早结束                |
| 恢复内容 | Corrected Text + Audio | Round Snapshot              |
| 状态修正 | 重新预测               | Complete → Incomplete       |

## 7. 流式音频切窗、Silero 与首尾边界

两者外层编码窗口都可写为 **960 ms 历史 + 160 ms 目标 + 40 ms 前视**，但具体缓冲初始化不同：SoulX 使用低幅随机噪声填充 1000 ms，Streaming 使用 1000 ms 零值填充。第一块切窗时，当前目标区可能包含 **40 ms 初始填充 + 120 ms 真实音频**，前视为本次真实音频尾部 40 ms；编码触发需要收到完整的 160 ms 真实音频。当前块的右侧 40 ms 是真实的等待成本；并不是 WhisperVQ 需要先接收 960 ms 的真实历史才能工作。

| 边界条件         | SoulX                                          | Streaming                                     |
| ---------------- | ---------------------------------------------- | --------------------------------------------- |
| 初始历史不足     | 低幅噪声 Padding                               | 零值 Padding                                  |
| 当前窗口尚未完整 | 等待，不缩短右侧 40 ms                         | 等待，不缩短右侧 40 ms                        |
| 短音频           | 初始化填充使收到约 160 ms 真实音频即可首轮编码 | 同左                                          |
| 结尾 Flush       | 由调用方持续送静音或补齐                       | Detector 无自动 Flush；由调用方控制 trailing  |
| Silero           | 既有 SoulX 状态服务路径以语义状态为主          | 可选 Silero，起点和 Round Resume 触发与其关联 |

Streaming 的另一个特点是将传统声学 VAD 与语义状态模型组合。

它支持：

* Silero VAD：负责语音开始和结束的外部门控。
* StreamingStateModel：负责真正的语义端点决策。

当前配置中：

| 参数                 | 数值   |
| -------------------- | ------ |
| Audio Back Size      | 960 ms |
| Chunk Size           | 160 ms |
| Audio Ahead Size     | 40 ms  |
| Silero Pre-roll      | 500 ms |
| Max Wait Time        | 2 s    |
| Max Wait Idle Tokens | 12     |
| Force Reset          | 10 s   |
| Round Resume Window  | 1 s    |

其中：

```
N_wait = 2.0 / 0.16 ≈ 12
```

需要特别注意：`max_wait_time` 是按模型状态步数累计的逻辑时间，并不是实际墙钟等待时间。

Silero 关闭时，模型可以直接进入状态预测流程，适用于离线评测。

## 8. 阶段性总结：模型层改造的边界

从整个技术链路来看，两者的差异可以归纳为四个层次。

第一，模态接入方式不同。

SoulX 使用显式 Projector；Streaming 将 Projector 输出预计算并折叠进 Embedding Table。前者模块独立、灵活，后者推理路径更简洁。

第二，训练策略不同。

SoulX 使用分阶段训练和 LoRA，强调保留预训练能力；Streaming 的状态预测采用全参训练，强调针对当前任务进行整体优化。

第三，优化目标不同。

SoulX 使用七项加权 CE 进行联合监督；Streaming 进一步引入混淆放大、Focal 和 Transition Loss，将优化重点放在端点决策错误上。

第四，推理决策不同。

SoulX 通过 ASR 文本引导、KV Rollback 和启发式规则处理状态预测；Streaming 使用纯音频输入、合法状态约束、Confidence Correction 和 Round Resume。

最终可以这样理解：

| 技术层   | SoulX            | Streaming         |
| -------- | ---------------- | ----------------- |
| 模态融合 | 显式投影         | Embedding Folding |
| 训练范式 | 分阶段 + LoRA    | 单阶段 Full FT    |
| 监督方式 | 多目标联合监督   | 混淆感知状态优化  |
| 决策机制 | ASR + Heuristic  | FSM + Confidence  |
| 在线恢复 | Text KV Rollback | Round Resume      |

核心结论：StreamingStateModel 并不是重新设计了一套音频编码器，而是在 SoulX 的音频表示和流式时间骨架基础上，重新设计了模态接入、状态预测训练目标以及在线决策机制。

## 9. KV 回滚与轮次恢复：两个不同问题

**SoulX KV Rollback** 发生在外部 ASR 对既有文本作出修订时：此前作为条件输入的文本已经写入 Qwen3 KV Cache，服务需要恢复旧检查点，再按修订后的文本重放。这解决的是 **ASR 文本历史与 KV 一致性**。

**Streaming Round Resume** 发生在模型已经输出 `complete` 之后，用户又在很短时间内续说时：设计意图是保留前一轮的 Audio/State 序列、KV、音频缓冲、编码游标和事件，将末尾 `complete` 改为 `incomplete`，继续同一轮。这解决的是 **假端点/过早 Complete**，不是 ASR 文本纠错。

**当前实现限制**：`StreamingStateIterator` 在 Complete 时保存 `RoundSnapshot`，但 `StreamingUtteranceDetector.accept()` 随后执行 `reset()`，内部 `reset_states()` 将 `_round_snapshot` 设为 `None`。下一次 Silero `start` 虽会触发 `_try_resume_round()`，却没有快照可恢复。因此 **标准封装下该能力尚未真正生效**。要启用需要在 Complete 后使用保留快照的软 Reset，并验证 1 s 墙钟窗口、`reset_gen`、pending 音频拼接和 KV 截断/恢复逻辑。

SoulX 与 Streaming 都维护 KV Cache，但回滚对象不同。

| 对比维度       | SoulX Text KV Rollback                         | Streaming Round Resume                                       |
| -------------- | ---------------------------------------------- | ------------------------------------------------------------ |
| 触发原因       | 级联 ASR 后续结果修订先前文本                  | Complete 后短时间内用户再次开口                              |
| 回滚对象       | 最近文本注入点之后的模型上下文                 | 当前轮次的整体状态上下文                                     |
| 恢复数据       | 文本前 KV Checkpoint、修订文本、衔接状态与音频 | RoundSnapshot：content、KV、speech_data、游标、状态事件等    |
| 核心修正       | 删除旧文本影响，重放修订后的文本               | 将末尾 Complete 撤销为 Incomplete                            |
| 目的           | 防止错误转写污染后续状态预测                   | 防止过早端点把同一句话切成两轮                               |
| 当前实现注意点 | 文本修订路径在 SoulX 状态服务中执行            | 标准 detector 的 Complete 后 reset 会清空 snapshot，默认封装下恢复未贯通 |

SoulX 的文本回滚属于“输入内容被修订后的上下文一致性修复”；Streaming 的 Round Resume 属于“话轮边界被过早提交后的事务撤销”。两者都可能恢复 KV，但不能称为相同算法。

## 10. 后处理、超时与话轮生命周期

| 场景                     | SoulX                                                        | Streaming                                                    |
| ------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 用户正常持续讲话         | `nonidle`，持续引导文本与状态                                | `nonidle`，增量音频状态                                      |
| 语义未完成而停顿         | `incomplete` 后进入静音等待                                  | `incomplete` 后累计 `idle` 状态步                            |
| 完成状态                 | 最终整轮 ASR、输出 `speak`、复位                             | 输出 Semantic Complete end，Detector 结束段                  |
| 长期没有文本增量         | `mistake_len` 阈值触发 Complete/Incomplete 二态比较          | 不使用 ASR 文本 `mistake_len`                                |
| 等待兜底                 | 服务端连续 8 个 idle Chunk 后最终 ASR + `speak`；官方评测没有该分支 | `max_wait_time=2.0 s` 配置离散为 12 个 160 ms step，返回 `Exceeded_max_wait_time`，不发 Complete |
| 长时间空闲               | 服务端 `history_len>200` Chunk（约 32 s）且非 wait / 非 speaking 时 reset；官方评测不启用 | 62 个 idle step，约 9.92 s Force Reset                       |
| 过早 Complete 后迅速续说 | 文本 KV Rollback 并不直接解决此问题；未记录 SoulX 同类 Round Snapshot 回滚 | Round Resume 设计窗口 1 s，但当前标准 Detector 链路不可达：Complete 后 reset 清空 Snapshot |

Streaming 的在线逻辑包含三种不同时间尺度：

| 机制         | 时间 / 计数                 | 触发依据                          | 目的                             |
| ------------ | --------------------------- | --------------------------------- | -------------------------------- |
| Round Resume | 1 s                         | Complete 后 Silero 再次报告 start | 撤销过早 Complete，续接同一轮    |
| Max Wait     | 2 s，约 12 个 160 ms 状态步 | Incomplete 后持续 Idle            | 防止无限等待续说                 |
| Force Reset  | 约 10 s，约 62 个状态步     | 长时间持续 Idle                   | 清理旧轮状态，防止缓存和状态漂移 |

这三个机制不是简单的三个超时参数。Round Resume 依赖新的声学起点事件；Max Wait 依赖语义模型输出的 Idle 序列；Force Reset 是长时间空闲后的状态清理。并且 Round Resume 在当前标准 detector 的 Reset 调用链中存在快照被清空的问题，因此技术报告应区分设计意图与默认入口的实际行为。

## 11. 工程与 UX 影响：从状态事件到对话动作

SoulX 对话应用消费状态服务输出的事件，而不是让 VAD 模型直接管理 LLM、TTS 和播放器。对话控制层结合状态事件与当前助手执行状态，判断是否触发 Barge-in。

```mermaid
flowchart TB
    subgraph S["状态预测与状态服务"]
      A["PCM / GLM / Qwen3"] --> B["状态后处理"]
      B --> C["状态事件：nonidle / speak / backchannel"]
    end
    subgraph APP["对话应用控制层"]
      C --> D["TurnTaking"]
      D --> E["读取当前会话状态"]
      E --> F{"助手正在生成或播放？"}
      F -->|"有效插话"| G["触发 Barge-in"]
      F -->|"否"| H["继续监听 / 新话轮处理"]
      G --> I["设置 stop_event"]
      G --> J["发送 stop_audio"]
      I --> K["停止 LLM / TTS 生成"]
      J --> L["Frontend Player Abort"]
      K --> M["修正 Assistant History"]
      L --> M
    end
```

状态事件由状态服务单向送入对话控制层；停止生成、停止播放等命令由对话应用向 LLM/TTS/前端发出。因此控制链路不是“VAD 收到状态后直接停掉助手”，而是“对话服务接收用户状态，并结合助手当前状态作出中断决策”。

### Assistant History 与实际播放内容一致

LLM 可能已经生成完整回答，但 TTS 只播放了其中一部分。用户插话后，如果仍把完整生成文本写入对话历史，下一轮回答模型就会错误地认为用户已经听到未播放的内容。

```text
LLM 已生成：
今天的天气不错，建议你带伞，下午可能会下雨。

实际播放：
[已播放：今天的天气不错，建议你带伞。]
[未播放：下午可能会下雨。]

用户实际听到：
今天的天气不错，建议你带伞。

修正后的 Assistant History：
今天的天气不错，建议你带伞。
```

SoulX 应用层按已播放时长与总音频时长的比例近似截断文本，再将截断结果写入历史。该方法不是逐 token 的精确语音对齐，但能减少“模型历史记录了用户没听过的话”这一类上下文不一致。

### Streaming 接入此类对话系统时的接口职责

Streaming 输出状态和语音段事件，但其 `runtime/infer.py` 不负责回答生成、TTS 或播放器控制。若将它接入 SoulX 对话应用，需要适配状态事件协议，并由对话控制层完成：

1. 将 Streaming 的 start / end 事件映射为 TurnTaking 可消费的用户话轮事件。
2. 在 end 事件后按需调用独立 ASR，生成回答 LLM 所需文本；Streaming woASR 本身不输出转写。
3. 将 nonidle / start 映射为潜在 Barge-in 信号，但仍由对话应用检查助手是否正在生成或播放。
4. 复用 stop_event、stop_audio、TTS 停止、播放器 Abort 和 Assistant History 截断。
5. 统一 40 ms look-ahead 的时间戳口径，避免将音频边界时间与实际可用时间混淆。

## 12. 综合结论与组合架构建议

在系统组合时，建议将 Streaming 的 **状态事件** 作为 Dialogue Server / TurnTaking 的用户侧输入之一，而不是让 Streaming 直接决定是否停止 TTS。对话控制需要同时知道助手是否正在生成、TTS 是否正在合成、播放器已实际播放到哪里，才能决定 Barge-in 和历史修正。SoulX 的文本与缓存维护逻辑仍可独立作为最终转写/上下文服务使用，**无需把 Streaming 的 woASR 改回在线 ASR 文本条件**。

```mermaid
flowchart TB
  PCM["用户 PCM 音频"] --> ST["Streaming State Model<br/>Audio-only + FSM"]
  ST --> EV["用户状态 / Start / End 事件"]
  EV --> TT["TurnTaking：结合助手运行状态决策"]
  LLM["回答 LLM"] --> TTS["流式 TTS"]
  TTS --> PLAYER["前端播放缓冲"]
  LLM --> TT
  PLAYER --> TT
  TT --> D["Dialogue Server：启动 / 停止 / 取消"]
  D -. "取消后续生成" .-> LLM
  D -. "取消合成" .-> TTS
  D -. "Abort 未播放音频" .-> PLAYER
  PLAYER --> HIST["按已播放文本修正 Assistant History"]
  classDef state fill:#DBEAFE,stroke:#3975BB,color:#17365D
  classDef control fill:#EDE9FE,stroke:#8064A2,color:#44315D
  classDef output fill:#DCFCE7,stroke:#27965A,color:#14532D
  class PCM,ST,EV state
  class TT,D control
  class LLM,TTS,PLAYER,HIST output
```

**TODO（待确认）**：实际 Dialogue Server 的事件协议、播放器播放进度回传、TTS 取消确认、Assistant History 截断方式和最终 ASR 数据源，需要对照具体服务实现核对；上图是建议的职责分层，不应误写成已经核实的唯一部署实现。

Streaming 的改造可归纳为五个互相独立但协同的层次：

1. **表示层**：SoulX 运行时执行 Codebook Lookup + Projector；Streaming 将 16384 个有效 code 的 Projector 输出预计算为扩展 Embedding 行。
2. **输入层**：SoulX 状态序列显式包含 ASR 文本与 EOS；Streaming 标准 woASR 路径移除显式文本条件，以音频与状态交错序列预测状态。
3. **参数层**：SoulX Stage 3 LoRA 增量可合并进 Qwen3 权重；Projector 输出被 Folding 到 Audio Embedding。两项转换作用于不同参数。
4. **训练层**：SoulX 使用七项加权 CE 的联合监督；Streaming 使用混淆感知 CE、Focal 和 Transition 辅助项，重点强化 Complete / Incomplete 判别。
5. **推理层**：SoulX 依靠 ASR 文本修订与 KV Rollback 保持识别上下文一致；Streaming 依靠 FSM、Confidence Correction、Max Wait、Force Reset 和设计中的 Round Resume 管理状态序列。

Streaming 初始化时继承 SoulX 的音频表示映射，并不意味着训练后仍保持严格等价；扩展 Audio Embedding、共享 LM Head 和 Transformer 都可能在 Full Fine-tuning 中更新。相应地，ASR 能力保持不能仅凭初始化权重来源推断，必须单独回归验证。

## 13. 关键纠错与待确认事项

SoulX 的 Stage 3 参数更新必须以论文 Figure 6(c) 及与论文一致的 `debug_config.yaml` 为准：Qwen3 基座冻结，仅训练 LoRA；Projector 冻结；GLM tokenizer / Codebook 冻结。仓库 `train_config.yaml` 中 `freeze_projector=false` 是可切换的通用训练模板，不等于论文流程或发布 checkpoint 的实际训练设置。不能把模板开关值直接写成论文 Stage 3 的参数更新策略。

Streaming 的参数继承发生在模型转换阶段：SoulX Stage 3 LoRA 增量被 merge 到 Qwen3 对应线性层，Projector 对全部 16384 个有效 Code 的输出被预计算并写入扩展 Embedding。随后 Streaming 状态训练使用 Full Fine-tuning，因此它训练的是转换后的标准模型参数，而不是继续训练独立 Projector 或保留独立 LoRA 分支。

## 14. 服务端与 Runtime 工程兜底：统一对照（V10 新增）

以下对照将模型、运行时、服务端和评测 Harness 分层，避免将工程规则误认为模型能力。

### 14.1 两套系统的主要兜底机制

| 维度                      | SoulX 服务端 `service/model.py`                              | SoulX 官方评测 `duplex_inference.py`            | Streaming `runtime/infer.py`                                 |
| ------------------------- | ------------------------------------------------------------ | ----------------------------------------------- | ------------------------------------------------------------ |
| 状态转移约束              | 未记录与 Streaming 同类的全局合法后继掩码                    | 同服务端核心逻辑                                | `_ALLOWED_NEXT_STATES`，非法 logits 置 `-inf`                |
| `incomplete` 后超时       | 连续 `idle` ≥ `max_wait_num` 后最终 ASR，返回 `speak` 并 reset | 无服务端 `max_wait_num` 强制回复分支            | 12 个连续 `idle` step 后返回 `Exceeded_max_wait_time`，不发 `complete` |
| `nonidle → idle` / 无文本 | `max_mistake_num` 触发 complete/incomplete 二选一            | 同样有强制二选一                                | 通过 FSM 和置信度门控处理，不等同于 SoulX 的 mistake 逻辑    |
| 置信度改判                | 使用 complete/incomplete logits 的规则性二选一               | 同服务端                                        | `p(idle) ≤ 0.75` 或 `p(complete) ≤ 0.5` 时可改为 `nonidle`   |
| VAD 起点 / 终点           | 当前材料未记录同等 Silero 起点保护链路                       | 同服务端评测逻辑                                | Silero `start` 后首步 idle 可强制 nonidle；Always IDLE 可直接 end |
| 长静音清理                | `history_len > 200` Chunk（约 32 s）且非 wait / 非 speaking 时 reset | 评测入口另有 `single_round` reset               | 62 个 idle step（约 9.92 s）Force Reset                      |
| 假端点恢复                | 未记录同类 Round Snapshot 回滚                               | 不适用                                          | `_try_resume_round` 代码存在，但标准 Detector 链路 Complete 后立即 `reset()`，`_reset_round_state()` 清空 Snapshot（`runtime/infer.py:288,709`）；当前标准链路不可达 |
| ASR 异常                  | 返回空字符串，继续服务                                       | 返回空字符串                                    | woASR 主路径不依赖级联 ASR；异常处理按调用层                 |
| 模型前向异常              | 会话 / 服务层处理，按 WebSocket 与服务循环边界               | 无逐文件 try/except，可能中断整批               | Runtime 无全局 try/except，向上抛；部分评测脚本逐文件 catch  |
| 音频输入异常              | 坏 Base64 跳过；WebSocket 异常关闭连接                       | 评测输入异常按脚本处理                          | 音频边界保护与 IO fallback                                   |
| Backchannel 特殊处理      | 尚未检测到语音时 reset；wait 中设 `wait_idle_cnt=1`          | 不执行上述服务端处理；只映射状态                | `_ALLOWED_NEXT_STATES` 不含 `ID_BACKCHANNEL`，标准 Runtime 不可达；800 条状态流 0 次 |
| Unknown State             | `else` 分支 reset 回 idle                                    | 直接记录 `unknown`；本次 `official_zh` 有 2 个  | 由合法状态候选掩码约束                                       |
| `single_round`            | 服务端默认关闭，依赖跨 Chunk wait 监控                       | 启用；Complete / Incomplete 后 reset            | 不适用                                                       |
| Far-field / history 清理  | 服务端启用 RMS 0.02 与 200 Chunk 清理                        | 未启用                                          | 采用不同的 Silero / Idle 机制                                |
| Round Resume 实际可达性   | 未记录同类机制                                               | 不适用                                          | `_try_resume_round` 位于 `runtime/infer.py:312–341`；Complete 后 reset 清空 Snapshot（`:288, :709`），当前标准链路不可达 |
| 运行时异常传播            | ASR 异常返回空串；Server 处理坏音频与连接异常                | ASR / Decode 异常空串；模型前向异常可能中断整批 | Runtime 前向 / VAD 异常向上抛；评测脚本逐文件 catch          |

### 14.2 关键阈值统一表

| 系统               | 参数                       |                     值 | 对应名义时长 | 说明                                            |
| ------------------ | -------------------------- | ---------------------: | -----------: | ----------------------------------------------- |
| SoulX 服务端       | `max_wait_num`             |                      8 |       1.28 s | `incomplete` 后静音达到阈值，强制 ASR + `speak` |
| SoulX 官方配置文件 | `max_wait_num`             |                      5 |        0.8 s | 现有记录显示官方评测脚本未读取该配置            |
| SoulX 服务端       | `max_mistake_num`          |                      3 |       0.48 s | 连续 nonidle 无 ASR 文本的修正阈值              |
| SoulX 官方评测     | `max_mistake_num`          |                      5 |        0.8 s | 评测入口默认值                                  |
| SoulX 服务端       | `far_field_threshold`      |               0.02 RMS |            — | 仅未检测到语音且误判 nonidle 时重置             |
| SoulX 服务端       | `history_len`              |              200 Chunk |      约 32 s | 长时间无语音清理                                |
| SoulX 服务端       | `SESSION_TTL_SEC`          |                   60 s |         60 s | 每 10 s 扫描 GC                                 |
| Streaming Runtime  | `max_wait_time`            | 2.0 s 配置值 / 12 step |    约 1.92 s | 超时返回 end reason，不伪造 complete            |
| Streaming Runtime  | `max_force_idle_token_num` |                62 step |    约 9.92 s | Force Reset                                     |
| Streaming Runtime  | `round_resume_window`      |                  1.0 s |          1 s | Complete 后再次起声的恢复窗口                   |
| Streaming Runtime  | Confidence Gate            |             0.75 / 0.5 |            — | idle / complete 概率门控                        |

### 14.3 对评测设计的直接要求

1. 同一份原始音频至少保存模型原始状态、后处理状态、最终事件三层输出。
2. 分开统计模型自身 `complete` 的准确性与工程超时事件触发率；`Exceeded_max_wait_time` 不计作 `complete`。
3. SoulX 服务端与官方评测结果必须分别报告，不能把 `max_wait_num=8` 的服务端结果和官方 `duplex_inference.py` 结果视为同一推理协议。
4. Streaming 需要记录 FSM Mask、Confidence Correction、Silero 起点保护、wait timeout、Force Reset 和 Round Resume 各自的触发次数。
5. 做模型公平比较时，建议同时报告 raw-model 结果和统一后处理协议下的结果；产品体验评估则另外报告完整工程链路。
6. 对 Round Resume 额外报告 snapshot 保存率、恢复触发率、恢复成功率、恢复窗口内音频重复 / 丢失率。

### 14.4 本批运行证据与指标影响

以下统计来自本次提供的代码审查、状态流模拟和运行记录。它们是特定入口 / 数据包的实测或模拟结果，不应外推为所有部署配置下的固定表现。

| 运行证据                      | SoulX                                                        | Streaming                                                    |
| ----------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 评测结果口径                  | 官方 `official_zh`：68.7%                                    | 新 pack：56.8%；旧 states：80.3%                             |
| Wait 超时对 Incomplete 的影响 | 按服务端 `max_wait_num=8` 模拟，206 条严格判对的 Incomplete 中 205 条会在 8 个 idle Chunk 后被强制 `speak` | 12 个 idle step 后发 `Exceeded_max_wait_time`，不发 Complete |
| 晚 Complete 观察              | —                                                            | 观察到 74 条句尾之后才出现 Complete；不是 Wait Timeout 产生  |
| Backchannel                   | `official_zh` 状态流中模型输出 151 次；服务端有 Backchannel 特殊计数处理 | 800 条状态流中 0 次；当前合法后继集合不含 `ID_BACKCHANNEL`   |
| Unknown State                 | 官方评测 `official_zh` 中记录 2 个；服务端 else 分支 reset   | 由状态候选掩码限制                                           |
| ASR 异常                      | 官方 ASR wrapper 日志多次出现 `ASR recognition failed`，异常转为空串 | woASR 主路径不依赖级联 ASR                                   |
| 音频 IO fallback              | —                                                            | 340 条 16 kHz 单声道；400 条 24 kHz 单声道与 60 条 48 kHz 立体声走 fallback |
| Always IDLE                   | —                                                            | 代码启用，本批未观察到                                       |
| Force Reset                   | —                                                            | 代码存在，本批基本未触发                                     |
| Round Resume                  | —                                                            | 当前标准链路不可达；无 `Round resumed` 日志                  |

**指标解释：**

1. SoulX 官方 68.7% 与服务端强制 `speak` 的产品事件口径不是同一个指标。205 / 206 的模拟结果说明服务端等待兜底会显著改变 Incomplete 事件结果；不得将这些强制事件计为模型 Complete。
2. Streaming 的 74 条晚 Complete 是模型 / 状态解码路径观察，不应归因于约 1.92 s 的 Wait Timeout，因为该超时只输出 `Exceeded_max_wait_time`。
3. Streaming 新 pack 56.8% 与旧 states 80.3% 必须连同 pack、标签和后处理配置一起报告，不能省略数据产物版本。
4. Backchannel 在 SoulX 官方状态流中出现 151 次，而 Streaming 标准 Runtime 因合法状态掩码而不可达。这是训练标签与推理允许状态集合之间的差异，不应简单归因为模型没有学会 Backchannel。
5. Streaming 800 条状态流 0 次 Backchannel，是本批观察结果；代码层面的不可达原因是 `_ALLOWED_NEXT_STATES` 中没有 `ID_BACKCHANNEL`。

### 14.5 统一结论

SoulX 的关键兜底更偏向服务端话轮策略：`incomplete` 等待达到阈值后，最终 ASR 并强制返回 `speak`；另有 mistake 修复、远场噪声重置、历史清理和会话 GC。官方评测复用了部分修正逻辑，但没有服务端 wait 超时强制回复分支。

Streaming 的兜底更多位于模型 Runtime：每步合法转移掩码、概率门控、Silero 起点保护、wait 超时事件、长静音 Force Reset 和 KV Cache 修复。其 wait 超时明确返回 `Exceeded_max_wait_time`，不把超时伪装成语义 `complete`。Round Resume 虽有代码和 1 s 窗口定义，但当前标准 Detector 链路因 Complete 后 reset 清空 Snapshot 而不可达；Backchannel 也因 `_ALLOWED_NEXT_STATES` 缺少 `ID_BACKCHANNEL` 而不可达。两者策略目标相似，但语义与事件协议不同。

### 14.6 SoulX 三条运行路径：代码归属与指标边界

SoulX 的“官方评测”“在线服务端”和“完整对话系统”不是同一条运行链路。对比 Streaming Runtime 时，应先确定讨论的是哪一条 SoulX 路径。

| SoulX 路径                  | 代码入口                                                     | 职责                                                         | 与 68.7% 的关系      |
| --------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ | -------------------- |
| 官方 training-code 批式评测 | `SoulXDuplugModel/eval/scripts/duplex_inference.py` + `eval/official_duplex_run.py` | `duplex_inference.py` 是核心推理循环；`official_duplex_run.py` 是本地启动器，负责权重路径、本地 ASR 等配置；生成 `eval_results/official_{child,zh,en}/*_states.json` | **68.7% 来自此路径** |
| main 在线 turn-taking 服务  | `SoulXDuplugModel/main/server.py` + `main/service/model.py`  | FastAPI WebSocket 在线轮次 / 端点判定，输出 `turn_state`（`idle/nonidle/speak/wait/backchannel`）；执行 wait、far-field、history、Backchannel 等服务端逻辑 | **不参与 68.7%**     |
| 完整对话系统                | `SoulX-Duplug-GH/dialogue_system`                            | 回答 LLM、TTS、打断、历史截断、AudioWorklet 播放等对话 UX    | **不参与 68.7%**     |

**需要特别避免的归属错误：**

- `max_wait_num=8` 强制 `speak`、far-field reset、`history_len>200`、Backchannel wait 计数、Unknown State reset，属于 `main/` 在线 turn-taking 服务，不属于 `eval/` 批式评测。
- `official_duplex_run.py` 是本地启动器 / ASR wrapper；核心状态推理循环在 `eval/scripts/duplex_inference.py`。
- `main/server.py` 是 turn-taking WebSocket，不运行回答 LLM / TTS。
- LLM、TTS、Barge-in、历史截断和 AudioWorklet 播放属于独立 `dialogue_system`，不能合并描述为 `main/server.py` 的内部模块。

### 14.7 Streaming 工程证据的代码归属

本报告中 Streaming 的工程机制均来自自研 `StreamingStateModel/runtime/infer.py` 及其评测脚本，不属于 SoulX：

| 机制                         | 代码来源                                   | 当前结论                                                     |
| ---------------------------- | ------------------------------------------ | ------------------------------------------------------------ |
| `_ALLOWED_NEXT_STATES`       | `runtime/infer.py:57–65`                   | 每步合法后继掩码；无允许转移指向 `ID_BACKCHANNEL`，因此 Backchannel 在标准 Runtime 不可达 |
| `_finalize_state` 置信度门控 | `runtime/infer.py:427–435`                 | 0.75 / 0.5 阈值，每步执行                                    |
| Silero start 首步兜底        | `runtime/infer.py:540–542`                 | 首步 idle 强制 nonidle                                       |
| Always IDLE                  | `runtime/infer.py:478–484`                 | Silero end 且全程 idle 时直接 end；本批未观察到              |
| Wait Timeout                 | `runtime/infer.py:580–582`                 | 12 个 idle step，约 1.92 s，返回 `Exceeded_max_wait_time`，不发 complete |
| Force Reset                  | `runtime/infer.py:564–568`                 | 62 个 idle step，约 9.92 s                                   |
| Round Resume                 | `runtime/infer.py:312–341`、`:288`、`:709` | 代码存在，但标准 Detector Complete 后 reset 清空 Snapshot，当前链路不可达 |
| 评测逐文件异常捕获           | `eval_manifest_stream.py:174–176` 等       | 属于评测入口容错，不是 Runtime 全局 try/except               |

本次 Easy-Turn zh 的输入格式统计为 340 条 16 kHz 单声道、400 条 24 kHz 单声道、60 条 48 kHz 立体声；后 460 条走音频 IO fallback。该数据只描述本批评测输入。
