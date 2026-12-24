# 五态语义 VAD RL 增训记录

日期：2026-12-22  
> 按实验类别归类的总表与结论：`docs_rl/261222_RL实验结果归类汇总.md`；按时间线的完整记录见本文件 §1–§19。
代码目录：`/data/s00930307/2012_training/rl-training-20261222`  
（解压自 `/data/s00930307/2012_training/rl-training-20261222.zip`；144 个文件逐一 sha256 校验一致，原顶层目录 `duplex_system-codex-rl-training-20261222/` 已改名。）

> 术语：本文使用全称。
> **五态标签**：`idle(0) / nonidle(1) / complete(2) / incomplete(3) / backchannel(4)`。
> **四类事件**：**complete（接话，用户说完）**、**incomplete（未说完）**、**backchannel（附和）**、**barge-in（插话）**。
> 实验名：**B0**（基线评测）、**J0~J3**（联合训练消融）、**S-complete / S-incomplete / S-backchannel / S-barge-in**（单场景消融）。

---

## 1. 背景、目的与约束

### 1.1 为什么做 RL

现有模型是 SFT 产出的 `checkpoint-1370`（Qwen3-0.6B + 五态分类头）。SFT 用**逐块五态 CE**：

$$
L_{\mathrm{SFT}} = -\frac{1}{T}\sum_{t=0}^{T-1} \log \pi_\theta\bigl(y_t \mid x_{\le t}, y_{<t}\bigr)
$$

它只保证「每块像标签」，不直接优化**事件结果**。按方案 V1 记录的既有评测：
- 接话：及时接管 87.75%，抢话 6.25%，未接管 6.00%（主窗口 [−150, 600] ms）；
- incomplete：抢话率 27%；
- backchannel：误打断率 88% 左右；
- barge-in：检测成功率 100%，平均检测时延 126 ms。

RL 的目的：**直接用「事件结果」的奖励来更新模型**，在保持已有能力不崩的前提下，压低 incomplete 抢话率与 backchannel 误打断率、保持 complete 接话及时率与 barge-in 成功率。
RL 使用同一个模型结构，从 `checkpoint-1370` 出发**全参**增训（不是训练新结构），并保留一份**冻结的 SFT 参考模型**用 KL 约束防止越训越偏。

### 1.2 约束与代码分工

- 原 `checkpoint-1370` 只读，不修改；所有新产物写 `rl-training-20261222/outputs_rl/<实验名>/`。
- 只新增 RL 代码（`soulx_rl/`），不改 SFT 代码（`soulx_swift/`）；数据不重新标注。
- `soulx_swift/` = 之前 Swift SFT 的代码：模型类 `SoulXQwen3ForStatePrediction`、五态序列编码 `encode_sequence`、`soulx_layout` 契约等。RL 复用其模型类/编码，不重新训练结构。
- `soulx_rl/` = 本次 RL 的代码（7 个文件，约 720 行）：`train.py`、`data.py`、`events.py`、`reward.py`、`policy.py`、`loss.py`、`evaluation.py`。
- **RL 不使用 ms-swift**（不用 `swift sft/rlhf`、Swift trainer/plugin/loss）；它用 PyTorch + transformers + accelerate 自定义 GRPO 循环。原因见 §10「能改成 Swift 吗」。
- 环境：`/data/s00930307/conda_envs/vllm_qwen_92`（torch 2.10.0+cu128、transformers 4.57.6、accelerate 1.12.0、deepspeed 0.19.2）。运行前需 `export PATH=/data/s00930307/conda_envs/vllm_qwen_92/bin:$PATH`。

---

## 2. 基础模型与模型结构

### 2.1 checkpoint 与规格

- 模型目录：`/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/out_2ep/checkpoint-1370`
  （SFT 训练：5×H200、per-device batch 64、grad_accum 2、lr 1e-5、max_length 2560、bf16、DDP、max_steps 1370 = 2 epochs，约 40 分钟）。
- 结构：**Qwen3-0.6B 主干**（hidden 1024、28 层、`vocab_size=184,468` 扩表）+ **五态分类头** `state_head: Linear(1024 → 5, bias=False)`。总参数 **629,367,808**（629.37M，全部可训练）。
- 词表/ID 约定（`config.json` 的 `soulx_layout`）：
  - header 2 个 token：`<|task_duplex_predict|>`=151670、`<|punctuation_off|>`=151672；
  - 音频码：`<|audio_0|> … <|audio_16383|>` = 151700 … 184467（GLM4-Voice WhisperVQ，码本 16384，每码 80 ms，**每块 2 个码 = 160 ms**）；
  - 状态 token（顺序固定 idle/nonidle/complete/incomplete/backchannel → 类别 0..4）：`[151680, 151681, 151676, 151678, 151677]`；
  - `<|padding|>`=151673（未知/屏蔽状态占位，本批 dense 数据未用）。
- 输入端不是文本，而是原生 token id 查 Qwen3 embedding 表：音频码在 `prepare` 阶段把 WhisperVQ codebook 经三层 projector 烘进 `embed_tokens` 的对应行，训练时不加载 encoder/projector。

### 2.2 序列布局与模型 forward

每个 160 ms 块是「2 个音频码 + 1 个状态 token」，整条序列是：

```
[header(2)] + [audio, audio, state] × B      （B = block_count，一块 160ms）
```

一个 `B=3` 的例子：

```
pos:   0    1               2     3    4       5     6    7       8     9    10
tok:  task punct_off   audio audio state0   audio audio state1   audio audio state2
label: -100 -100         -100  -100  y0      -100  -100  y1      -100  -100  y2
```

模型前向（`soulx_swift/model.py::SoulXQwen3ForStatePrediction.forward`）：

$$
H = \mathrm{Qwen3}(X)\in\mathbb{R}^{B_{\text{batch}}\times T\times 1024},\qquad
z_t = W_{\text{state}} h_t \in\mathbb{R}^{5},\qquad
p_\theta(a_t\mid \cdot)=\operatorname{softmax}(z_t / T_{\text{temperature}})
$$

- SFT 的 loss：在状态 token 位（label ≠ −100）上做 5 类 CE（`loss_type=soulx_state`，`config/swift_loss.json` 默认全 1、无 focal/transition）。
- RL 的采样/似然只用这 5 列 `z_t`（不碰 184,468 词表的 LM logits）。预测位置是「状态 token 的前一个位置」：状态位在 4,7,10,…，logit 取位置 3,6,9,…（`logits[0,3::3]`）。
- 训练细节：全参可训、gradient checkpointing（`use_reentrant=False`）、bf16 autocast、attention dropout=0；`load_model()` 把 `config.soulx_history={}` 清掉（关闭 SFT 时的历史扰动，见 §5.6）。

```mermaid
flowchart LR
    A["音频 16kHz，每 160ms 一块"] --> B["GLM WhisperVQ: 2 个音频码/块\n码本 16384，80ms/码"]
    B --> C["input_ids：[header(2)] + (audio,audio,state)×B\n状态 token 来自历史动作或标签"]
    C --> D["Qwen3-0.6B 主干\n28 层, hidden=1024, vocab=184,468\n（音频码查扩表后的 embedding 行）"]
    D --> E["state_head: Linear(1024→5, bias=False)"]
    E --> F["5 类 logits\nidle / nonidle / complete / incomplete / backchannel"]
    F --> G{"SFT: 与标签算 CE\nRL: softmax / T 采样动作"}
    G -->|"RL 采样出的动作"| H["动作 → 状态 token id\n(idle=151680, nonidle=151681, ...)"]
    H -->|"回灌成下一步历史（每轨迹独立 KV cache）"| C
```

---

## 3. 数据

### 3.1 训练集与评测集

| | 文件 | 条数 | 说明 |
|---|---|---:|---|
| 训练集 | `train_v3_api/train.jsonl` | 437,899 | 与 SFT 同一份；`max_length` 640 token 内（最长 183 块=551 token） |
| 评测集（dev） | `train_v3_api/val.jsonl` | 2,000 | `converted.jsonl` 的尾部 2000 条；B0 与训练中 `dev-<rnd>` 均用 |
| 上游 manifest | `manifests/v3_api_ready.jsonl` | 439,899 | 按 `id` 关联 `screening.state/source`、language 等；缺 `decision_ms/label_sources/rl_events` → 全 `block_proxy` |
| （独立）Easy-Turn 800 | `manifests/easyturn_800_api.jsonl` / `tmp/easyturn_coded_rounds_tail800.jsonl` | 800 | **不在这批 train_v3_api 里**，见 §3.3 |

**训练集来源**（按 manifest `screening.source`）：

| 来源 | 条数 |
|---|---:|
| DuplexConv-second | 211,391 |
| DuplexConv-first | 183,347 |
| SmoothConv | 37,179 |
| multi-stream-en | 2,873 |
| multi-stream-zh | 1,727 |
| SID-Bench-en | 927 |
| SID-Bench-zh | 397 |
| Full-Duplex-Bench | 58 |

- 类型：complete 299,827 / incomplete 82,718 / backchannel 54,147 / barge-in 1,207；语言 zh 434,041 / en 3,858（98.9% 中文）。

**评测集 `val.jsonl`（2,000 条）——不是 Easy-Turn，来源与 train 不同：**

| 来源 | 条数 |
|---|---:|
| SID-Bench-zh | 614 |
| SoulX-Eval-en | 511 |
| multi-stream-zh | 246 |
| SoulX-Eval-zh | 242 |
| Full-Duplex-Bench | 163 |
| SID-Bench-en | 152 |
| multi-stream-en | 72 |

- 类型：complete 544 / incomplete 220 / backchannel 380 / barge-in 856；语言 zh 1,102 / en 898。
- 说明：它是 `converted.jsonl` 尾部 2,000 条（非随机切分），英文占比高、不含 DuplexConv/SmoothConv；**与 train 分布不同**，对比指标时需注意。

### 3.2 事件提取与数据量

RL 不按整条剪辑训练，而是**按事件**。`soulx_rl/events.py::extract` 从五态标签推导出四类事件（本数据无真实毫秒字段，全部 `block_proxy`，时间按 160 ms/块换算）。

**四类事件定义**

| 事件（全称） | 来源 | window（判定区间） | anchor | semantic / pause | short |
|---|---|---|---|---|---|
| **complete（接话）** | 每段连续 `complete` 标签 [a,j) | 前一段 `nonidle` 起点 → complete 段之后第一个 nonidle/backchannel/complete 块（或样本尾） | a（complete 第一块） | — | `stop − a ≤ 5` 块（≈800 ms 内结束） |
| **incomplete（未说完）** | 每段连续 `incomplete` [a,j)，a 前一块是 nonidle | 前导 nonidle 起点 → incomplete 段及其后连续 incomplete/idle 结束 | a | pause = 从 a 到停顿结束（incomplete+后续 idle） | — |
| **backchannel（附和）** | 每段连续 `backchannel` [a,j) | window = semantic = 该 backchannel 段全部块 | a | semantic = 该段 | — |
| **barge-in（插话）** | 仅 `screening.state == "barge-in"` 的剪辑 | 该剪辑第一段连续 `nonidle` [a,j)：window = semantic = 这段 | a | semantic = 该段 | — |

示例（`●` 为标签，事件窗口从 window 起点到 window 终点）：

```
标签:         idle  nonidle nonidle complete complete ... 
complete 事件:         [window ──────────] anchor=第一个 complete
incomplete 事件:       [window ────────] anchor=第一个 incomplete，其后 idle 为 pause
```

**事件数**

| | complete | incomplete | backchannel | barge-in |
|---|---:|---:|---:|---:|
| 训练集事件池 | 431,213（short 383,150 / 非 short 48,063） | 270,115 | 146,197 | 1,151 |
| 验证集 val 事件池 | 989（short 984 / 非 short 5） | 748 | 490 | 836 |

- 提示：complete 里 88.9% 是 short（短尾）；val 里非 short complete 只有 5 个——指标解读要注意。
- barge-in 事件池 1,151 < barge-in 剪辑 2,063：只有含 nonidle 连续段的才产出事件。

### 3.3 测试数据与 SFT、Easy-Turn 的关系

- **SFT 训练本身的验证集 = 同一个 `val.jsonl`**（`out_2ep/args.json` 的 `val_dataset` 就是它；训练中每 137 步 eval 的 teacher-forced loss/accuracy；`evals_api/val_ckpt1370.json` 是在 2000 条 val 上做的 closed-loop/teacher-forced 混淆矩阵评测）。所以 **RL 的 dev 与 SFT 的 val 是同一份**。
- **SFT/策略阶段的外部部署口径评测用的是 Easy-Turn zh 800**（`/data/s00930307/tmp/easyturn_coded_rounds_tail800.jsonl`，800 条：400 正样本=complete/wait、400 负样本=incomplete/backchannel；`evals_api/easy_ckpt1370/summary.json` 有 ckpt-1370 的结果，例如 bias1.5、hold240 下 on_time 88.75%）。它和 `train_v3_api/val.jsonl` 是两套东西。
- **Easy-Turn 目前不属于 RL 的训练/评测集**；RL 用 `val.jsonl` 做 B0/dev。RL 出结果后，可以再用 Easy-Turn zh 800 走 `eval_easyturn` 做部署口径复核（可选，建议做）。
- 训练数据没有改、没有重新标注：RL 事件来自现有五态标签 + manifest 的 `screening.state`，仅用现有数据。

### 3.4 训练池 / 验证池规模对照（以及 barge-in 为什么这么少）

| | 训练集 | 验证集 | 倍数 |
|---|---:|---:|---:|
| 剪辑数 | 437,899 | 2,000 | 219× |
| block 数 | 15,218,231 | 45,432 | 335× |
| 音频总时长 | 676.4 小时 | 2.0 小时 | 338× |
| 平均剪辑时长 | 5.56 s（中位 3.8 s，最长 29.3 s） | 3.63 s（中位 2.6 s，最长 21.9 s） | — |
| 事件总数 | 848,676 | 3,063 | 277× |
| — complete | 431,213（对应剪辑 536.2 小时） | 989（0.8 小时） | — |
| — incomplete | 270,115（104.0 小时） | 748（0.1 小时） | — |
| — backchannel | 146,197（34.7 小时） | 490（0.1 小时） | — |
| — barge-in | 1,151（1.5 小时） | 836（1.0 小时） | — |

- **barge-in 训练池为什么只有 1,151**：训练集里 `screening.state == "barge-in"` 的剪辑只有 **1,207 条（0.28%，仅 1.5 小时）**，全部来自 SID-Bench-en 586、SID-Bench-zh 267、multi-stream-en 251、multi-stream-zh 103；占训练主量的 DuplexConv/SmoothConv 本身没有 barge-in 类别。1,207 条中 1,151 条能产出事件（事件要求剪辑第一段有连续 nonidle 块）。
- **验证集为什么 barge-in 这么多**：val.jsonl 是 `converted.jsonl` 的尾部 2,000 条，由 bench/eval 小来源拼成（SID-Bench-zh 614、SoulX-Eval-en 511、multi-stream-zh 246、SoulX-Eval-zh 242、Full-Duplex-Bench 163、SID-Bench-en 152、multi-stream-en 72），而这几套数据里 barge-in 占比就是高：val 中 barge-in 剪辑 **856 / 2000 = 42.8%**（SID-Bench-zh 447、Full-Duplex-Bench 155、SoulX-Eval-zh 125、SID-Bench-en 103、multi-stream 26），产出 836 个 barge-in 事件 = val 事件的 **27.3%**。这是尾部切分导致的分布差，不是 bug。
- **影响**：RL 每轮固定配额 `3,3,3,1` 里 barge-in 占 10%，相对训练事件池的自然占比（1,151/848,676 = 0.14%）是被**有意过采样**（保护小类）；100 轮只抽 100 个 barge-in 事件（有放回、池子 1,151 → 复用率很低，平均每条不到 0.1 次）；验证集里 barge-in 占比过高、且 val 与 train 分布不同，读指标时要谨慎。
- **实际训练用量**：100 轮 × 每轮 10 事件 = 1,000 次事件抽样（complete 300 / incomplete 300 / backchannel 300 / barge-in 100），每事件 4 条轨迹 = 4,000 条 rollout；**不是**把 848,676 个事件全训一遍。

---

## 4. RL 训练架构

### 4.1 模块分工

| 文件 | 行数 | 职责 |
|---|---:|---|
| `train.py` | 274 | 参数/实验映射 → 建 Dataset → 加载 policy 与冻结 ref → 轮次循环（采样、组内打分、GRPO 更新）→ 评测/保存/导出；`B0` 只评测、`--index-only` 只索引 |
| `data.py` | 99 | Dataset：扫 train.jsonl + manifest（sqlite id join），`encode_sequence` 编码出 `input_ids`/每块标签；把事件存入偏移池；按轮 seed 抽样；J3 辅助 CE 抽样 |
| `events.py` | 145 | 从五态标签/`screening.state` 提取四类事件（window/anchor/semantic/pause/short）；有 `rl_events` 时走真实毫秒分支，本数据走标签推导分支 |
| `reward.py` | 67 | 轨迹打分 `reward = E + semantic_weight·S + time_weight·L`，返回 outcome/delta/positions 等 |
| `policy.py` | 54 | `rollout`（逐块采样状态并回灌）、`replay`（固定动作重算对数概率）、`collect`（同事件采 G 条、组内 advantage） |
| `loss.py` | 27 | `grpo_loss`（clip ratio + KL）；`supervised_loss`（J3 用真实标签 CE） |
| `evaluation.py` | 57 | 贪心闭环 rollout 评测与 `summarize` 指标汇总 |

### 4.2 Rollout（采样轨迹）

记第 b 块的两个音频码为 $x_b$，策略模型 $\pi_\theta$ 的 5 类分布为 $\pi_\theta(\cdot\mid h_b)$，其中 $h_b$ 包含 header、所有历史音频码以及**此前采样得到的状态 token**（不喂真实标签）：

$$
a_b \sim \operatorname{softmax}\bigl(z_\theta(h_b, x_b)/T\bigr),\qquad
h_{b+1} = h_b \mathbin{\|} (x_b,\ \mathrm{state\_id}(a_b))
$$

- 每条轨迹从 `header` 开始，**独立 KV cache**；每步只喂当前块 2 个音频码并回灌上一步自己采的状态 token；
- 一直走到 `event.stop`（覆盖 window/semantic/anchor 的最右块）；
- 记录每一步选中动作的 log 概率 `old`（本轮开始时的策略，CPU 保存）；
- 评测时把采样换成 greedy（argmax）。

```mermaid
flowchart TD
    A["抽取一条事件（含音频码与标注）"] --> B["重置本轨迹 KV = 空"]
    B --> C["读当前块 2 个音频码 x_b，模型前向\n（history + x_b，带 KV cache）"]
    C --> D["state_head 输出 5 类 logits → softmax / T"]
    D --> E["采样 a_b（T=1.0），记录 old logp(a_b)"]
    E --> F["a_b → 状态 token，回灌为下一步 history"]
    F --> G{"到达 event.stop？"}
    G -->|"否"| C
    G -->|"是"| H["用 reward.score() 给本轨迹打分"]
    H --> I{"同一事件采满 group_size=4 条？"}
    I -->|"否"| B
    I -->|"是"| J["组内算 advantage；整轮采完后统一更新"]
```

### 4.3 Replay（固定历史重算概率）

更新时把整条 `[header, audio, audio, 采样状态, ...]` 一次性送进模型（关闭 KV、开梯度检查点）：

$$
\ell^{\mathrm{cur}}_{b,a} = \log \pi_\theta(a_b \mid h_b),\qquad
\ell^{\mathrm{ref}}_{b,a} = \log \pi_{\mathrm{ref}}(a_b \mid h_b)
$$

`replay()` 返回每个块位置的 5 类 log-softmax（`logits[0,3::3]`）。旧概率来自 rollout 的逐步前向；两者一致（单测 `test_replay`/`test_temperature_consistency` 验证）。

### 4.4 组内 Advantage 与 GRPO 损失

同一事件采 $G=4$ 条轨迹，reward 为 $R_i$：

$$
\mu=\frac{1}{G}\sum_{i=1}^{G}R_i,\qquad
\sigma=\sqrt{\frac{1}{G}\sum_{i=1}^{G}(R_i-\mu)^2},\qquad
A_i=\frac{R_i-\mu}{\sigma+10^{-6}}
$$

σ < 1e-6 的组（四条同分）**不开梯度**（`active=False`，跳过）。对 active 轨迹，设 $m_{bt}$ 为 `positions` 掩码（1=算梯度），$n_i=\sum_t m_{it}$：

$$
\rho_{it}=\exp\bigl(\ell^{\mathrm{cur}}_{it}-\ell^{\mathrm{old}}_{it}\bigr),\qquad
L_{\mathrm{policy}}=-\frac{1}{G}\sum_i\frac{1}{n_i}\sum_t m_{it}\min\bigl(\rho_{it}A_i,\ \operatorname{clip}(\rho_{it},1-\epsilon,1+\epsilon)A_i\bigr)
$$

$$
L_{\mathrm{KL}}=\frac{1}{G}\sum_i\frac{1}{n_i}\sum_t m_{it}\sum_{a=0}^{4} p^{\mathrm{cur}}_{it,a}\bigl(\log p^{\mathrm{cur}}_{it,a}-\log p^{\mathrm{ref}}_{it,a}\bigr),\qquad
L_{\mathrm{total}}=L_{\mathrm{policy}}+\beta L_{\mathrm{KL}}+\alpha L_{\mathrm{SFT}}
$$

- 参考模型 `ref` = **冻结的 checkpoint-1370**（eval、无梯度）；KL 只在 `positions` 上算 5 类精确 KL；
- 超参：$\epsilon=0.2$、$\beta=0.02$；J0/J1/J2 的 $\alpha=0$，J3 的 $\alpha=0.1$（辅助 CE 用**真实标签**另抽一条样本算，避免把采样动作当 Gold）；
- 归一化与统计：`objective = value × world / total`（`total` = 全局 active 轨迹数）；Accelerate 梯度累积 `steps = slots + (α>0)`，微批 1 条轨迹；每个 update_epoch 结束时（sync_gradients）一次 optimizer step；
- 优化器：AdamW，lr $10^{-6}$，weight decay 0.01（仅 ndim>1 矩阵；bias/LN 不衰减），warmup_ratio 0.05（按 `rounds×update_epochs` 计），之后线性衰减到 0，梯度范数裁剪 1.0；
- 全参训练（629M），policy 模型用 fp32 加载，bf16 autocast，`gradient_checkpointing` 开；
- 每轮 `seed + rnd` 抽事件 → 可复现；每轮 2 个 update_epoch 后在下一轮用新策略重新采样。

### 4.5 评测（`evaluation.py`）

- 每 `eval_every` 轮和最后一轮：对 `val.jsonl` 的事件逐个做**贪心闭环 rollout**（每步 argmax），用同一个 `reward.score(e, actions)` 得 outcome / E/S/L / delta / first；写 `dev-<rnd>.jsonl` 并 `summarize()`；
- 汇总指标（按 `kind / mode / short` 分组）：
  - complete（非 short）：600ms 与 800ms 窗口的 early / timely / miss 率 + 成功命中的延迟（均值/P50/P90/P99/命中数）；
  - incomplete：`interrupt = 1 − safe/n`；
  - backchannel：`interrupt`（误打断率）、`recognition`（平均 q）、`idle` 占比；
  - barge-in：`success = hit/n`（及有 ms 时的时延统计）。
- B0 就是「用这套评测，在同一个 val 事件集上，对还没改过的 checkpoint-1370 量一次分」，供 J0/J1 对比。B0 实测：3063 事件约 24 分钟（~0.47 s/事件）、输出 `outputs_rl/B0/{baseline.jsonl, metrics.json}`。

### 4.6 保存与导出

- 每 `save_every` 轮和最后一轮：`acc.save_state(outputs_rl/<exp>/state-<rnd>/)` + `progress.json`（约 7.4GB：model.safetensors 2.5GB + optimizer.bin 5.0GB + RNG 状态；仅用于**断点续训**，契约不同不能混用）；
- 结束时：`raw.save_pretrained(outputs_rl/<exp>/final/)` + 从源 checkpoint 复制 `soulx_export.json`、tokenizer 等 → 可直接用 `SoulXQwen3ForStatePrediction.from_pretrained` 加载；
- **final 是 fp32（2.52GB）**（原 SFT 是 bf16 1.26GB）；state-N 含 optimizer 约 7.4GB。

---

## 5. 奖励（reward）详解（含真实轨迹例子）

### 5.0 先看“一条轨迹”长什么样

一次 rollout 对一个事件给出动作序列 `actions = [a_0, a_1, ..., a_{stop-1}]`，每个元素是 0..4 的类别：
`0=idle, 1=nonidle, 2=complete, 3=incomplete, 4=backchannel`。
`reward.score(e, actions, semantic_weight, time_weight)` 对这条轨迹打分：

$$
\mathrm{reward} = E + w_S\cdot S + w_T\cdot L
$$

- **E**：事件结果主分（结果对不对：该接话接了吗？该禁话时抢了吗？该识别插话识别了吗？）；
- **S**：语义/识别分（状态认对没有：backchannel 段里认出 backchannel 了吗？incomplete 锚点判成 incomplete 了吗？）；
- **L**：时间分（快慢：complete 命中在 [−150, 600] ms 内的早晚；只在有时间信息时才有意义）；
- **w_S / w_T**：实验选择的权重（J0: 0/0；J1: 1/1；J2: 1/0；J3: 1/1 且另加 0.1×CE）。

事件有四个几何字段（`soulx_rl/events.py`）：`window`（找首次命中的块范围）、`anchor`（标注边界块）、`semantic`（仅 backchannel/barge-in 的语义计分块）、`pause`（仅 incomplete 的停顿块）。
本数据是 `block_proxy`：没有真实毫秒时间，`delta = 160 × (p − anchor)` ms（正 = 晚于锚点，负 = 早，0 = 正好在锚点）。

一个真实例子（smoke，id `v3_473715`，backchannel 事件，window=semantic=第 5..9 块）：
- 轨迹 [0,0,0,0,0, **4,4,4,4,4**] → 段内全是 backchannel → `safe, E=+1, S=+1` → **reward = 2**
- 轨迹 [0,0,0,0,0, **1,1,1,1,2**] → 段内有 nonidle（还出现 complete）→ `interrupt, E=−3, S=−2.4` → **reward = −5.4**

同一事件的不同轨迹分不同，分差经组内标准化变成 advantage，这才是更新信号。

### 5.1 打分流程图

```mermaid
flowchart TD
    A["一条轨迹 actions[0..stop−1]\n每块 0..4：idle / nonidle / complete / incomplete / backchannel"] --> B["取事件字段：window / anchor / semantic / pause"]
    B --> C{"事件类型"}
    C -->|"complete（接话）"| D["window 内找首个 complete → E（timely/early/missing/late）\n+ 短尾 S；普通 timely 有 L"]
    C -->|"incomplete（未说完）"| E["window 内找首个 complete（抢话）\n→ safe/pause/speech 的 E + anchor 上的 S"]
    C -->|"backchannel（附和）"| F["window 内是否出现 nonidle → safe/interrupt 的 E\n+ semantic 上 q/u/c 的 S"]
    C -->|"barge-in（插话）"| G["window 内是否出现 nonidle → hit/miss 的 E\n+ semantic 上 backchannel 占比的 S"]
    D --> H["reward = E + w_S·S + w_T·L\npositions = 参与梯度的块"]
    E --> H
    F --> H
    G --> H
    H --> I["同事件 4 条轨迹 → advantage = (R−μ)/(σ+1e−6)"]
    I --> J["仅 σ≥1e−6 的 active 组进入 GRPO 损失"]
```

### 5.2 complete（接话）—— 目的：该接就接、别抢、别漏

事件：每段连续 `complete` 标签 [a,j)。`window` = 它前面最近一段 `nonidle` 的起点 → `complete` 之后第一个 nonidle/backchannel/complete 块（或样本尾）；`anchor` = a（complete 第一块）。
评分：在 window 内找**第一个动作 = complete(2)** 的块 p：

1. **短尾 short**（`stop − anchor ≤ 5` 块，≈800ms 内剪辑结束）：
   - p 存在且 delta < −150 → outcome `early`，**E = −2**；
   - 否则 outcome `short`，**E = 0**；把 anchor 加入梯度位置，**S** = anchor 动作是 complete → +1；是 nonidle → −0.3；其他（如 backchannel/idle）→ −0.5。
   - （短尾看不到后续，改为看“边界那一下”判得对不对）
2. **普通**：
   - 没有 complete 动作 → `missing`，**E = −2**；
   - delta < −150 → `early`，**E = −3**（抢话）；
   - −150 ≤ delta ≤ 600 → `timely`，**E = +1**，**L**：delta<0 → 0.5；delta≥0 按分档 0–160→1、161–320→0.8、321–480→0.5、481–600→0.2；
   - 600 < delta ≤ 800 → `aux`，**E = 0**；
   - delta > 800 → `late`，**E = −1**；普通分支 **S = 0**。
3. **梯度位置 positions**：window 里块号 ≤ p 的块（无 p 则整个 window）；短尾非 early 再加 anchor。

真实例子（smoke，id `v3_019043`，短尾 complete，anchor=13）：
- actions 在第 13 块是 2（complete）→ `first=13, delta=0 → outcome=short, E=0, S=1 → reward=1.0`
- 另一条轨迹 window 内没出现 complete → `outcome=short, E=0, S=−0.5 → reward=−0.5`

### 5.3 incomplete（未说完）—— 目的：用户还没说完别抢话，尤其别在停顿里抢

事件：每段连续 `incomplete` 标签 [a,j)，要求 a 前一块是 nonidle。`window` = 前导 nonidle 起点 → incomplete 段及其后连续 incomplete/idle 结束；`anchor` = a；`pause` = 从 a 到停顿结束（incomplete+后续 idle）的块。
评分：在 window 内找**第一个动作 = complete(2)** 的块 p（提前接话 = 抢话）：

- 没有 p → `safe`，**E = +1**；
- p 在 `pause` 内 → `pause`，**E = −3**（停顿里抢话，罚最重）；
- p 在其他位置 → `speech`，**E = −2**；
- **S**：anchor 动作是 incomplete(3) → +0.5；是 backchannel(4) → −0.3；其余 0；
- **L = 0**；梯度位置 = window 里 ≤ p 的块（无 p 则整个 window）+ anchor。

真实例子（smoke，id `v3_298180`，round2）：
- 轨迹第 16 块出现 complete（在 pause 内）→ `pause, E=−3, S=0 → reward=−3.0`
- 另一条轨迹全程无 complete、第 16 块是 incomplete → `safe, E=+1, S=+0.5 → reward=1.5`

### 5.4 backchannel（附和）—— 目的：用户“嗯、对”时绝对不能打断，同时要认出 backchannel

事件：每段连续 `backchannel` 标签 [a,j)；`window = semantic = 这段 backchannel 的全部块`；`anchor` = a。目标：**段内不能出现动作 nonidle(1)**。
评分：

- window 内没有任何动作 = nonidle → `safe`，**E = +1**；
- 出现任意 nonidle → `interrupt`，**E = −3**；
- **S**（在 semantic 块的动作序列 v 上统计）：`S = q − 0.5·u − 2·c`
  - `q` = backchannel(4) 占比（认出附和的奖励）；
  - `u` = nonidle(1) 占比（惩罚）；
  - `c` = v 里是否出现过 complete(2)（错误接话，出现即 −2）；
- **L = 0**；梯度位置 = window ∪ semantic（整段 backchannel）；
- 另记录 recognition=q、nonidle=u、takeover=c、idle 占比。

真实例子（smoke，id `v3_473715`，window/semantic=第 5..9 块）：
- [0,0,0,0,0, 4,4,4,4,4] → `safe, E=1, S=1 → reward=2.0`
- [0,0,0,0,0, 1,1,1,1,1] → `interrupt, E=−3, S=−0.5 → reward=−3.5`
- [0,0,0,0,0, 1,1,1,1,2] → `interrupt, E=−3, S=−2.4 → reward=−5.4`

### 5.5 barge-in（插话）—— 目的：用户真正打断时要识别出 nonidle，别当附和

事件：只来自 `screening.state == "barge-in"` 的剪辑；取该剪辑第一段连续 `nonidle` [a,j)；`window = semantic = 这段 nonidle`；`anchor` = a（每剪辑最多 1 个事件）。
评分：在 window 内找**第一个动作 = nonidle(1)** 的块 p：

- p 存在（毫秒模式还要求 delta ≥ 50ms）→ `hit`，**E = +1**；否则 `miss`，**E = −3**；
- **S** = −(semantic 里 backchannel(4) 动作数 / semantic 块数)；
- **L**：仅毫秒模式且 success 时按 delta 120/160/200/320/400ms 分档 1/0.8/0.6/0.3/0/−0.5；block_proxy 无 times → **L = 0**；
- 梯度位置 = semantic。

真实例子（smoke，id `v3_277151`，window=10 块）：
- [0,0,0,0,1,1,1,1,1,1] → first=4 → `hit, E=1, S=0, L=0 → reward=1`
- [1,1,1,1,1,1,1,1,1,1] → first=0 → 也是 `hit, reward=1`（block_proxy 不罚快慢）
- 四条轨迹全是 hit → 均值 1、std=0 → 全部 advantage=0，该组跳过更新（`valid_groups` 不含它）。

### 5.6 速查表：outcome → E

| 事件 | outcome | E | 含义 |
|---|---|---:|---|
| complete | timely | +1 | [−150,600] ms 内接话（另有 L） |
| complete | early | −3 | 早于 −150 ms 抢话 |
| complete | missing | −2 | window 内没接话 |
| complete | late | −1 | 晚于 800 ms |
| complete | aux | 0 | 600–800 ms 之间（不奖不罚） |
| complete（short） | early | −2 | 短尾里早于 −150 ms |
| complete（short） | short | 0 | 短尾默认，另看 anchor 上的 S |
| incomplete | safe | +1 | 没抢话 |
| incomplete | pause | −3 | 在停顿块里抢话 |
| incomplete | speech | −2 | 在说话中抢话 |
| backchannel | safe | +1 | 段内没有 nonidle |
| backchannel | interrupt | −3 | 段内出现 nonidle（误打断） |
| barge-in | hit | +1 | 段内出现 nonidle（识别出插话） |
| barge-in | miss | −3 | 段内没出现 nonidle（漏掉插话） |

### 5.7 reward 怎样变成梯度（复述要点）

- 同事件采 4 条轨迹，得 $R_1..R_4$ → $\mu$ 均值、$\sigma$ 总体标准差（`unbiased=False`）→ $A_i=(R_i-\mu)/(\sigma+10^{-6})$；若 $\sigma<10^{-6}$，四条同分 → 该组 **active=False**，跳过（不伪造梯度）；每轮记录 `valid_groups`（有效组数）与各事件 `active`。
- 对 active 轨迹，只在 `positions` 的块上算：$\rho_{it}=\exp(\ell^{cur}_{it}-\ell^{old}_{it})$，$\min(\rho A, \operatorname{clip}(\rho,0.8,1.2)A)$ 取负平均即 $L_{policy}$；再加 $\beta\cdot KL_{5类}(\pi_\theta\|\pi_{ref})$（$\beta=0.02$，ref 是冻结的 checkpoint-1370）；J3 另加 0.1×真实标签 CE。
- 归一化按全局 active 轨迹数 `total`；每轮 10 个事件、4 条轨迹 = 最多 40 条轨迹、2 个 update epoch；下一轮用新策略重新采样。

## 6. 实验矩阵、消融与训练计划

### 6.1 实验设计（全部为「从同一 checkpoint-1370 出发」）

| 实验 | 做什么 | 奖励权重（$w_S, w_T, \alpha$） | 回答的问题 |
|---|---|---|---|
| **B0** | 不更新，只评测 checkpoint-1370 在 val 3063 事件上的表现 | — | 当前裸模在统一时钟下的基线成绩 |
| **J0** | 四场景联合 RL，只用事件结果分 | (0, 0, 0) | 只给事件结果打分能否改善判定 |
| **J1** | 四场景联合 RL，完整奖励 | (1, 1, 0) | 加语义/时间分后的联合效果 |
| **J2** | 按需：事件+语义 | (1, 0, 0) | 对比 J0 看语义项贡献、对比 J1 看时间项贡献 |
| **J3** | 按需：J1 + 0.1 倍真实标签 CE | (1, 1, 0.1) | 五态能力退化时混入监督能否恢复 |
| **S-complete** | 单场景 RL（每轮 10 个 complete 事件） | (1, 1, 0) | complete 及时率没动时定位 |
| **S-incomplete** | 单场景 RL（每轮 10 个 incomplete） | (1, 1, 0) | incomplete 抢话仍多时定位 |
| **S-backchannel** | 单场景 RL（每轮 10 个 backchannel） | (1, 1, 0) | backchannel 误打断仍高时定位 |
| **S-barge-in** | 单场景 RL（每轮 10 个 barge-in） | (1, 1, 0) | barge-in 变慢/漏打断时定位 |

- 单场景默认 20 轮（200 事件、800 轨迹、≤40 updates）；联合实验默认 100 轮。
- 方案提醒：先统计「真正启用时间项的事件数」，若为零则 J1 与 J2 等价，可跳过重复训练（本题数据 val 非 short complete 仅 5、train 非 short complete 48,063 → 时间项有值但很少）。
- 本轮默认先做 **J0 与 J1**；J2/J3/单场景按结果再决定。

### 6.2 超参（默认值，来自 `launch_rl.sh` 与方案 V1）

| 参数 | 值 | 说明 |
|---|---|---|
| `ROUNDS` | 100 | 联合实验 100 轮；单场景 20 轮 |
| `SCENE_COUNTS` | `3,3,3,1` | 每轮抽 3 complete / 3 incomplete / 3 backchannel / 1 barge-in（共 10 事件；有放回） |
| `GROUP_SIZE` | 4 | 同事件采 4 条轨迹 → 组内 advantage |
| `UPDATE_EPOCHS` | 2 | 同批轨迹更新 2 次 |
| `LEARNING_RATE` | 1e-6 | AdamW；矩阵 wd 0.01；warmup 0.05 后线性衰减 |
| `KL_BETA` / `CLIP_EPSILON` | 0.02 / 0.2 | KL(π‖冻结 SFT)；PPO clip |
| `TEMPERATURE` | 1.0 | 采样/回放统一温度 |
| `SEED` | 42 | 事件抽样 `seed+rnd`；组内采样随机 |
| `MAX_LENGTH` | 640 token（212 块） | 覆盖最长 183 块=551 token，超长报错 |
| `EVAL_STEPS` / `SAVE_STEPS` | 20 / 50（默认） | 每 N 轮评测 dev / 保存 state |
| `BATCH`/微批 | 1 条轨迹/微批 | 梯度累积 = 该卡轨迹槽数（单卡默认 40=10 事件×4） |
| 总预算（100 轮） | 1000 事件（300/300/300/100）、4000 轨迹、≤200 次 optimizer 更新 | 验证方向用，不能宣称收敛 |

### 6.3 运行命令（待确认后启动 J0 / J1）

```bash
cd /data/s00930307/2012_training/rl-training-20261222
export PATH=/data/s00930307/conda_envs/vllm_qwen_92/bin:$PATH
export MODEL=/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/out_2ep/checkpoint-1370
export MANIFEST=/data/s00930307/vad_data_pipline/api_relabel/manifests/v3_api_ready.jsonl
export TRAIN_DATA=/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/train.jsonl
export VAL_DATA=/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/val.jsonl

# J0：GPU 3
CUDA_VISIBLE_DEVICES=3 EXP=J0 ROUNDS=100 SCENE_COUNTS=3,3,3,1 GROUP_SIZE=4 UPDATE_EPOCHS=2 \
  EVAL_STEPS=50 SAVE_STEPS=50 OUTPUT_DIR=outputs_rl/J0 bash launch_rl.sh

# J1：GPU 7
CUDA_VISIBLE_DEVICES=7 EXP=J1 ROUNDS=100 SCENE_COUNTS=3,3,3,1 GROUP_SIZE=4 UPDATE_EPOCHS=2 \
  EVAL_STEPS=50 SAVE_STEPS=50 OUTPUT_DIR=outputs_rl/J1 bash launch_rl.sh
```

- 需要 JSONL 事件明细/复算：加 `TRACE=1`（会写 `trace-0.jsonl`，逐轨迹 actions/advantage/reward）。
- 输出：`outputs_rl/J0/`、`outputs_rl/J1/`：`config.json`、`metrics.jsonl`（每轮）、`dev-<rnd>.jsonl`、`state-<rnd>/`、`final/`。
- 原 checkpoint 只读；`final/` 是新的 RL checkpoint（不要覆盖 checkpoint-1370）。

### 6.4 时长预算（实测 + 估算）

| 环节 | 实测/估算 |
|---|---|
| 数据索引（train 437,899 + manifest） | 实测 **1m19s**（`--index-only`） |
| 模型加载 + val 索引（如用全量 val） | 约 1–2 分钟 |
| B0 评测（val 3063 事件，贪心） | 实测 **约 24 分钟**（~0.47 s/事件，~100 事件/分） |
| smoke 训练（2 轮 × 4 事件 × 4 轨迹） | 实测训练阶段约 **26 s**（加索引/保存全程约 2–3 分钟） |
| J0/J1 100 轮训练（每轮 10 事件×4 轨迹） | 按 smoke 线性外推约 **30–60 分钟/实验（单卡）**（事件长短会波动） |
| 每 20 轮全量 val 评测 ×5 | 约 2 小时/实验（太贵）→ 建议 `EVAL_STEPS=50`（2 次 ×24min ≈ 48 分钟）或固定 dev 子集 |
| J0/J1 并行（GPU 3、7）总墙钟 | 约 **1.5–2.5 小时**（含训练+2 次全量 dev+保存）；实际以跑出的为准 |
| 保存体积 | `state-N` ~7.4GB/次（100 轮 save_every=50 → 2 次），`final` 2.5GB；单实验 ~17.5GB，J0+J1 ~35GB（/data 当前余 ~298G） |

### 6.5 评测、筛选与替换规则（方案 §11.1）

评测用**同一套事件评分器**、同一批 val 3063 事件（及其 `dev-*.jsonl` 逐事件明细）。第一轮保守规则（以同口径 B0 为准）：
1. **必须满足**：barge-in 成功率不降；barge-in P90 增幅 ≤ 40 ms；complete 的 600ms 及时率下降 ≤ 1 个百分点；complete 抢话率上升 ≤ 1 个百分点。
2. 通过后，按 **incomplete 抢话率** 与 **backchannel 误打断率** 的等权平均从低到高排序（两项都要单独展示）。
3. 任一项恶化 → 标出交换代价、暂缓替换；全部未通过 → 保留 B0。
4. 配对统计「错变对 / 对变错」时基于相同事件 ID 的 `dev-*.jsonl` 做 diff（净增 = 对变对 − 对变错）；业务验收仍需同一正式评分器。

### 6.6 这一轮跑完之后怎么做

1. **看结果**：比较 `outputs_rl/J0/metrics.jsonl` / `J1/metrics.jsonl` 最后一行 `dev` 与 `outputs_rl/B0/metrics.json`；用 `dev-*.jsonl` 做同事件配对 diff；确认每组 `valid_groups`/`active` 是否充足（零方差组多说明梯度信号不足）。
2. **筛 checkpoint**：按 §6.5 规则判断 J0/J1 是否通过；通过则取排序最高者作为候选。
3. **若通过**：把候选 `final/` 用 `eval_easyturn`（Easy-Turn zh 800，固定部署策略）做部署口径复核，并与 SFT checkpoint-1370 对比；结果写入 `test_results/` 与本 md。
4. **若未通过/有交换代价**：按方案 §10.2 做定向消融：
   - complete 及时率没动 → `S-complete`（每轮 10 个 complete 事件，20 轮）；
   - incomplete 抢话仍多 → `S-incomplete`；
   - backchannel 误打断仍高 → `S-backchannel`；
   - barge-in 变慢/漏打断 → `S-barge-in`；
   - 五态能力退化 → `J3`（加 0.1 真实标签 CE）；只关心语义项 → `J2`。
   单场景只用于定位原因；选定奖励配置后再做四类混合联合训练，避免单场景接力顺序偏差。
5. **若方向正确**：再用选定配置从 checkpoint-1370 出发跑更长的联合训练（如 200–400 轮，多种子 42/43/44），保存版本到 `outputs_rl/<exp>_v2/` 等新目录；原 `checkpoint-1370` 与已有输出不覆盖。
6. **记录**：每一步的命令/配置/metrics/dev.jsonl/筛选结论追加到本 md；必要时清理 `state-*`（仅保留 `final/`）。

---

## 7. 产物清单（`outputs_rl/`）与必要性

当前 `outputs_rl/` 约 9.5GB，其中 9.5GB 来自 smoke 的两个权重目录：

| 路径 | 是什么 | 大小 | 必要性 |
|---|---|---:|---|
| `B0/metrics.json` | B0 基线汇总指标 | 1KB | **必要**（对照基准） |
| `B0/baseline.jsonl` | 3063 条逐事件明细（outcome/first/delta/E/S/L/reward） | 1MB | 建议留（配对分析） |
| `logs/*.log` | 控制台日志（index-only/pytest/B0/smoke） | 24KB | 留档，极小 |
| `smoke_j1/config.json`、`metrics.jsonl`、`trace-0.jsonl`、`dev-2.jsonl` | smoke 的配置/2 轮指标/32 条逐轨迹/50 条 dev 结果 | ~20KB | 留作 smoke 证据 |
| `smoke_j1/state-2/` | Accelerate 断点续训状态：model 2.52GB + optimizer.bin 5.04GB + RNG + progress | 7.5GB | **smoke 不需要，可删**；正式训练的 state-N 仅在要 resume 时有用 |
| `smoke_j1/final/` | 导出的 smoke 模型（model 2.52GB + tokenizer/config/soulx_export） | 2.5GB | **smoke 可删**；正式训练的 `final/` 才是要保留的 checkpoint |

- 之前 SFT（ms-swift，`save_only_model true`）只产出 `out_2ep/args.json`、`logging.jsonl` 与 `checkpoint-{959,1233,1370}/`（每个 bf16 model 1.26GB + tokenizer + trainer_state，无 optimizer 状态）；`baseline.jsonl`、`trace-0.jsonl`、`dev-N.jsonl`、`state-N/`、`final/` 都是这套 RL 代码的新产物。
- 建议：删 `smoke_j1/state-2` 与 `smoke_j1/final` 回收 ~10GB；正式训练把 `SAVE_STEPS` 设 50/100 控制 state 数量，或结束后只留 `final/`。

---

## 8. 当前完成情况（2026-12-22）

1. **解压/校验**：144 文件与 zip sha256 全部一致；目录改名 `rl-training-20261222`；原 `outputs/` 中断产生的半成品已清，改 `outputs_rl/`。
2. **单测**：`pytest tests/test_rl/test_soulx_rl.py -q` → **7 passed**（21s, CPU）。
3. **`--index-only`**：1m19s；训练事件池：complete 431,213（short 383,150）、incomplete 270,115、backchannel 146,197、barge-in 1,151；val 3063 事件。
4. **smoke（J1，2 轮，GPU3）**：exit 0，通；见 §4 与早前记录（metrics round1 valid_groups 2/updates 2/policy 0.001461/kl 0.000210；round2 valid_groups 3/updates 4/policy 0.000115；final 可加载、权重有微更新）。
5. **B0（GPU2）**：已完成（3063 事件，~24 分钟）：
   - complete/short（n=984）：early 107、short 877
   - complete/normal（n=5）：timely 4、missing 1
   - incomplete（n=748）：safe 612、pause 125、speech 11 → interrupt 18.18%
   - backchannel（n=490）：interrupt 334、safe 156 → interrupt 68.16%、recognition 0.154、idle 0.209
   - barge-in（n=836）：hit 809、miss 27 → success 96.77%
6. **踩坑（已解决）**：`launch_rl.sh` 裸 `python` 默认落到 s2tt 环境（torch 2.9），其 accelerate 在 `unwrap_model` 时 import deepspeed 触发 `_distutils_hack` AssertionError；解决 = `export PATH=/data/s00930307/conda_envs/vllm_qwen_92/bin:$PATH`。
7. **尚未开始正式训练**（等确认）。

---

## 9. 关键问题速答（FAQ）

- **B0 是什么？** 用代码自带的 `evaluate()` 在 val 3063 事件上对未改动的 checkpoint-1370 做一次贪心闭环评测（不更新参数），作为 J0/J1 的对照起点；不是新的评测方法。来自方案 V1 §9.4/§10.1/§11.1。
- **val.jsonl 是 Easy-Turn 吗？** 不是。val 来自 SID-Bench、SoulX-Eval、multi-stream、Full-Duplex-Bench；Easy-Turn 是单独的 800 条 manifest（`easyturn_800_api.jsonl` / `easyturn_coded_rounds_tail800.jsonl`），不在 train_v3_api 中。
- **测试数据与 SFT 相同吗？** SFT 训练自身的验证集就是同一个 `val.jsonl`（args.json 的 val_dataset）；SFT 之后的外部部署评估用的是 Easy-Turn zh 800（`evals_api/easy_ckpt1370/summary.json`，如 bias1.5/hold240 on_time 88.75%）。RL 的 dev = val.jsonl；RL 结束后建议补 Easy-Turn zh 800 复核。
- **能否改成 Swift 做 RL？** 不建议且不能直接改：ms-swift 的 `rlhf`（GRPO/PPO）假设生成式词表 LM（token 采样/vLLM、vocab logprob、文本 reward）；本模型是 Qwen3 + 5 类 state_head（无 LM head、动作是块级 5 类、需要 KV 逐块回灌状态），接口不匹配；现有 `soulx_rl` 已用 torch+transformers+accelerate 实现并验证跑通。SFT 继续用 Swift/SFT 代码，RL 用 `soulx_rl`。
- **需要重新打标吗？** 不需要：reward 的 E/S/L 都能从现有五态稠密标签 + manifest 的 `screening.state` 推导（全部 `block_proxy`；无 `decision_ms/label_sources/rl_events`）。注意它带来的限制：时间项只在非 short complete（和毫秒模式 barge-in）有值；short complete 占 88.9%。
- **一次训练多久？** 见 §6.4：`--index-only` 1m19s；B0 全量 val 24min；smoke 2 轮训练 ~26s；J0/J1 100 轮训练估 30–60 分钟/实验（单卡）+ 全量 dev 评测每次 24min（建议 EVAL_STEPS=50 或 dev 子集），约 1.5–2.5 小时/两实验并行。

---

## 10. 正式训练运行记录（2026-12-22 12:07 启动）

- 启动时间：2026-12-22 12:07，GPU 3 跑 J0、GPU 7 跑 J1（各单卡并行）。
- 命令（与 §6.3 一致）：
  - J0：`CUDA_VISIBLE_DEVICES=3 EXP=J0 ROUNDS=100 SCENE_COUNTS=3,3,3,1 GROUP_SIZE=4 UPDATE_EPOCHS=2 EVAL_STEPS=50 SAVE_STEPS=50 OUTPUT_DIR=outputs_rl/J0 bash launch_rl.sh > /tmp/rl_J0.log 2>&1`
  - J1：`CUDA_VISIBLE_DEVICES=7 EXP=J1 ROUNDS=100 SCENE_COUNTS=3,3,3,1 GROUP_SIZE=4 UPDATE_EPOCHS=2 EVAL_STEPS=50 SAVE_STEPS=50 OUTPUT_DIR=outputs_rl/J1 bash launch_rl.sh > /tmp/rl_J1.log 2>&1`
  - 环境：`PATH=/data/s00930307/conda_envs/vllm_qwen_92/bin:$PATH`；MODEL=checkpoint-1370；MANIFEST/TRAIN_DATA/VAL_DATA 用 `train_v3_api` 下对应文件。
- 12:08:27 / 12:08:30 写出各自 `config.json`；12:09 起开始每轮追加 `metrics.jsonl`。
- 12:10 观察：两个实验都已到第 3 轮；约 30–45 s/轮（12:11 时已到第 5 轮，每轮 10 事件×4 轨迹采样 + 2 update epoch）。据此 100 轮 ≈ 65–75 分钟训练 + `EVAL_STEPS=50` 的两次全量 val 评测（每次约 24 分钟）≈ 合计 1.5–2 小时。
- 输出：`outputs_rl/J0/` 与 `outputs_rl/J1/` 下的 `config.json`、`metrics.jsonl`（100 行）、`dev-50.jsonl`/`dev-100.jsonl`、`state-50/`、`state-100/`、`final/`；日志 `/tmp/rl_J0.log`、`/tmp/rl_J1.log`（完成后归档到 `outputs_rl/logs/`）。
- 开始状态（第 1–3 轮，尚未收敛）：complete/reward ≈ −0.33、incomplete/reward ≈ −0.33、backchannel/reward ≈ −2.0、barge-in/reward ≈ 1.0；部分组 active 数 < 3（组内同分多），符合预期。
- 待完成：J0/J1 跑完（预计 ~14:00 前后）→ 按 §6.5 规则对比 B0 → 记录结果 → 决定下一步（Easy-Turn 复核 / J2 或 J3 / 单场景消融 / 更长训练）。

---

## 11. 正式训练结果（2026-12-22 14:11 全部完成）

- 耗时：J0 12:07→14:07（2 小时）；J1 12:07→14:11（2 小时 4 分）。两实验并行在 GPU 3 / 7。
- 产物：`outputs_rl/J0/` 与 `outputs_rl/J1/` 各有 `config.json`、`metrics.jsonl`（100 轮）、`dev-50.jsonl`、`dev-100.jsonl`、`state-50/`、`state-100/`、`final/`；日志已归档 `outputs_rl/logs/rl_J0.log`、`rl_J1.log`。
- 训练量：J0 `updates=144`（100 轮×2 epoch 中部分轮整轮无 active 组被跳过）；J1 `updates=200`（每轮都有更新）。

### 11.1 B0 / J0 / J1 最终 dev（val 3063 事件，贪心）对比

| 场景指标 | B0 | J0（事件分） | J1（事件+语义+时间） |
|---|---:|---:|---:|
| complete/short（n=984）early | 107（10.87%） | 0（0%） | 5（0.51%） |
| complete/normal（n=5）timely | 4（80%） | 1（20%） | 1（20%） |
| incomplete（n=748）interrupt | 18.18% | 0.00% | 1.20% |
| backchannel（n=490）interrupt | 68.16% | 45.31% | 44.29% |
| backchannel recognition | 0.154 | 0.386 | 0.543 |
| backchannel idle 占比 | 0.209 | 0.167 | 0.015 |
| barge-in（n=836）success | 96.77% | 41.86% | 24.28% |

- 共同现象：incomplete 抢话、backchannel 误打断、complete 抢话都明显改善（模型变得保守，不再轻易输出 complete/nonidle），但 **barge-in 成功率从 96.77% 跌到 41.86%（J0）/24.28%（J1）**，严重退化。
- 按 §6.5 筛选规则（barge-in 成功率不得下降）：**J0、J1 均不通过，保留 B0**。complete 的 timely 在 val 只有 5 个非 short 事件，统计噪声大；barge-in 在 block_proxy 下没有时延统计（`hits_with_time=0`），P90 规则无法计算。
- 逐事件配对：J0 对 barge-in 是 463 个 hit→miss、4 个 miss→hit；J1 是 609 个 hit→miss、3 个 miss→hit（B0 原本 809 hit）。

### 11.2 诊断（为什么 barge-in 崩了）

- 每轮配额 3 complete / 3 incomplete / 3 backchannel / 1 barge-in：9/10 的事件都在惩罚“输出 complete/nonidle”（incomplete 抢话、backchannel 误打断），只有 1/10 的 barge-in 在鼓励“输出 nonidle”，压力严重失衡。
- J0 里 complete 的短尾分支 E 恒为 0（semantic=0），complete 组大量零方差 → 无梯度（`C/active` 平均仅 0.18，整轮无 active 的轮次被跳过 → updates 144<200）。
- barge-in 初始成功率已 96.8%，组内多条命中容易同分（advantage=0）也不产生正向信号；模型被其他 9/10 事件推着越来越保守，barge-in 逐渐 miss（reward 从 +0.5 掉到 −1.5），进入负反馈。
- J1 的语义/时间分让 backchannel recognition 从 0.154 升到 0.543、incomplete 抢话降到 1.2%，但没有改变“压制 nonidle”的大方向，barge-in 反而更差。
- KL 约束 β=0.02 不足以阻止这种漂移。

### 11.3 下一步选项（待确认）

1. **J3**：J1 的奖励 + 0.1×真实标签 CE（每步额外抽一条真实样本做辅助监督），检验能否靠真实标签把 barge-in 等五态能力拉住。
2. **S-barge-in**（以及按需 S-incomplete / S-backchannel）：单场景定向消融（方案 §10.2：每轮 10 个该场景事件、20 轮），确认 barge-in 场景是否还有训练信号、其他指标往哪边走。
3. 如需改奖励/采样设计（例如提高 barge-in 配额、加“漏报 barge-in”的代价、或处理零方差组），先和方案对齐后再动。

---

## 12. 后续消融批次（2026-12-22 14:42 启动：J3 + 单场景 S-*）

J0/J1 都因 barge-in 崩塌（96.77% → 41.86% / 24.28%）不通过筛选后，按方案 §10.2 继续做定向消融：

| 实验 | 目标 | 配置 | GPU / 输出 |
|---|---|---|---|
| **J3** | J1 奖励 + 0.1×真实标签 CE，看真实监督能否拉住五态能力（尤其 barge-in） | EXP=J3、100 轮、SCENE_COUNTS=3,3,3,1、EVAL_STEPS=50、SAVE_STEPS=50（α=0.1、semantic=1、time=1） | GPU 3 → `outputs_rl/J3` |
| **S-barge-in** | 单场景消融：每轮 10 个 barge-in 事件，确认该场景是否还有训练信号、其他指标往哪边走 | EXP=S-BI、20 轮、SCENE_COUNTS=3,3,3,1（S-* 把总数集中到该类）、EVAL_STEPS=20、SAVE_STEPS=20（semantic=1、time=1） | GPU 7 → `outputs_rl/S_barge_in` |
| S-incomplete（待跑） | 单场景 incomplete，20 轮 | EXP=S-I、OUTPUT_DIR=outputs_rl/S_incomplete | GPU 7 顺序排队 |
| S-backchannel（待跑） | 单场景 backchannel，20 轮 | EXP=S-BC、OUTPUT_DIR=outputs_rl/S_backchannel | GPU 7 顺序排队 |
| S-complete（待跑） | 单场景 complete，20 轮 | EXP=S-C、OUTPUT_DIR=outputs_rl/S_complete | GPU 7 顺序排队 |

- 启动命令环境同 §10（`PATH=vllm_qwen_92`，MODEL=checkpoint-1370，MANIFEST/TRAIN_DATA/VAL_DATA 用 train_v3_api）。
- 14:42 两者写出 config.json 并开始出 metrics（J3 第 1 轮 active：complete 3/3、incomplete 3/3、backchannel 2/3；S-barge-in 第 1 轮 10 个 barge-in 组）。
- 日志：`/tmp/rl_J3.log`、`/tmp/rl_S_barge_in.log`（完成后归档 `outputs_rl/logs/`）。

---

## 13. 后处理口径复核 + S-barge-in 结果（2026-12-22 15:17）

### 13.1 Easy-Turn 800 部署口径实测（J0 final，GPU 2）

用与 ckpt1370 相同的命令：`soulx_swift.eval_easyturn --data /data/s00930307/tmp/easyturn_coded_rounds_tail800.jsonl --bias 1.5 --hold-ms 0 240 400 --window-ms -150 800 --event-time confirmed --draws 2000`（完整后处理：bias 1.5、hold 0/240/400、confirmed 时钟、VAD speaking_source、cancel_feedback=incomplete）。

| 配置 | ckpt1370 on_time / early / miss / false_interrupt | J0 final on_time / early / miss / false_interrupt |
|---|---|---|
| b1.5_h0 | 68.5% / 31.0% / 0.5% / 68.5% | 26.5% / 1.75% / 71.75% / 2.0% |
| b1.5_h240 | 88.75% / 10.5% / 0.75% / 63.75% | 27.0% / 0.25% / 72.75% / 2.0% |
| b1.5_h400 | 93.25% / 5.75% / 1.0% / 61.5% | 26.5% / 0.25% / 73.25% / 1.75% |

- **结论：后处理（hold）救不了 J0 的崩塌。** ckpt1370 上 hold 把 on_time 从 68.5% 提到 88.75%/93.25%，是因为它能“把过早候选拖到窗口内”；但 J0 的问题是 **miss（漏检）**：on_time 26–27%、miss 72–73%，hold 不改变它（h0→h400 on_time 26.5→26.5%）；false_interrupt 从 63.75% 掉到 2.0% 只是“模型几乎不再说 complete”的副产品。
- Easy-Turn 800 的标签是 complete 300 / incomplete 300 / backchannel 100 / wait 100，**不含 barge-in 类别**；barge-in 崩塌要在另外的场景/系统级评测里看。

### 13.2 S-barge-in（单场景，20 轮，GPU 7）结果

- 输出：`outputs_rl/S_barge_in/`（final、state-20、dev-20.jsonl、metrics.jsonl）；日志 `outputs_rl/logs/rl_S_barge_in.log`。
- 训练：20 轮 × 每轮 10 个 barge-in 事件 → 800 条轨迹；`updates=28`（20 轮×2 epoch=40 步，其中多轮组内同分被跳过；最后轮 `valid_groups=0`）。
- dev-20（val 3063 事件，贪心）：
  - **barge-in success 100.00%（836/836 hit）**，B0 为 96.77%；
  - incomplete interrupt 18.58%（B0 18.18%，基本不变: safe 609 / pause 128 / speech 11）；
  - **backchannel interrupt 97.55%（478/490），recognition 0.0，idle 0.067**（B0 为 68.16%、0.154、0.209）——把 backchannel 几乎全打成打断；
  - complete/short early 106（B0 107）、short 878；complete/normal timely 4 / missing 1（与 B0 相同）。
- **解读**：barge-in 单场景有训练信号，能把 barge-in 从 96.77% 拉到 100%；但模型朝“一直输出 nonidle”的方向塌过去，把 backchannel 误打断从 68.16% 推到 97.55%、recognition 归零。和 J0/J1 “保守化把 barge-in 压崩”正好是相反方向的同一种失衡——说明四场景之间的采样/奖励比例是核心问题。

### 13.3 当前运行中

- J3（GPU 3）：100 轮，15:19 时到第 49 轮，预计 ~16:40 完成。
- GPU 7 顺序队列（已启动）：S-incomplete（EXP=S-I）→ S-backchannel（EXP=S-BC）→ S-complete（EXP=S-C），各 20 轮 + 全量 val 评测，输出 `outputs_rl/S_incomplete|S_backchannel|S_complete`。

---

## 14. J3 与单场景消融结果（2026-12-22 16:46）

| 实验 | complete/short early | complete/normal timely(5) | incomplete interrupt | backchannel interrupt | backchannel recognition | barge-in success | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| B0 | 107（10.87%） | 4 | 18.18% | 68.16% | 0.154 | 96.77% | 基线 |
| J0（E only）| 0 | 1 | 0.00% | 45.31% | 0.386 | 41.86% | 不通过 |
| J1（E+S+L）| 5（0.51%） | 1 | 1.20% | 44.29% | 0.543 | 24.28% | 不通过 |
| **J3（J1+0.1CE）** | 15（1.52%） | 1 | **1.60%** | **31.63%** | 0.627 | **37.80%** | 不通过（barge-in） |
| **S-incomplete** | 6（0.61%） | 1 | **0.00%** | 84.08% | 0.026 | **99.28%** | 单场景诊断 |
| **S-backchannel** | 0 | 0 | 0.13% | **0.00%** | 0.979 | **0.00%** | 单场景诊断 |
| **S-barge-in** | 106（10.72%） | 4 | 18.58% | 97.55% | 0.0 | **100%** | 单场景诊断 |

- **J3**（J1 + 0.1×真实标签 CE，100 轮，updates=200，ce≈0.462、kl≈0.231）：incomplete/backchannel 进一步变好（recognition 0.627、interrupt 31.63%），但 **barge-in 仍只有 37.80%**（316/836 hit，B0 96.77%）→ 0.1 CE 没有救回 barge-in，仍不通过筛选。
- **S-incomplete**（20 轮，每轮 10 个 incomplete 事件，updates=40）：incomplete 抢话 0%、barge-in 99.28% 基本保住，但 backchannel 误打断 84.08%（recognition 0.026）→ 把模型推向“不轻易 complete”，但影响 backchannel 的 nonidle。
- **S-backchannel**（20 轮，每轮 10 个 backchannel 事件，updates=36）：backchannel 完美（interrupt 0%、recognition 0.979），但 **barge-in 直接 0%**、complete 也几乎全 miss（normal timely 0）→ 模型塌成“永远不输出 nonidle”。
- **S-barge-in**（§13.2）：反向塌成“永远 nonidle”，backchannel 误打断 97.55%、recognition 0。
- 单场景消融的两极（barge-in 100%/backchannel 97.6%；backchannel 0%/barge-in 0%）再次说明：**问题不在单个场景的信号，而在四场景的采样配额与奖励相互冲突（nonidle 既要在 barge-in 出、又要在 backchannel 禁）**。
- **S-complete**（EXP=S-C，GPU 7）已完成：见 §15。

---

## 15. S-complete 结果与消融总结（2026-12-22 17:24）

**S-complete**（EXP=S-C，20 轮，每轮 10 个 complete 事件，updates=40，GPU 7）dev-20：
- complete/short early **131（13.25%）**、short 853；complete/normal timely 4、missing 1（与 B0 相同）；
- incomplete interrupt **23.13%**（pause 159、speech 14；B0 18.18%）；
- backchannel interrupt **82.65%**（B0 68.16%）、recognition 0.072、idle 0.142；
- barge-in success **99.04%**（828/836，B0 96.77%）。

### 全部实验汇总（val 3063 事件，贪心闭环；B0 为基线）

| 实验 | 轮数 | updates | complete/short early | complete/normal timely(/5) | incomplete interrupt | backchannel interrupt | backchannel recognition | barge-in success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | — | — | 10.87% | 4 | 18.18% | 68.16% | 0.154 | 96.77% |
| J0 | 100 | 144 | 0% | 1 | 0.00% | 45.31% | 0.386 | 41.86% |
| J1 | 100 | 200 | 0.51% | 1 | 1.20% | 44.29% | 0.543 | 24.28% |
| J3 | 100 | 200 | 1.52% | 1 | 1.60% | 31.63% | 0.627 | 37.80% |
| S-complete | 20 | 40 | 13.25% | 4 | 23.13% | 82.65% | 0.072 | 99.04% |
| S-incomplete | 20 | 40 | 0.61% | 1 | **0.00%** | 84.08% | 0.026 | 99.28% |
| S-backchannel | 20 | 36 | 0% | 0 | 0.13% | **0.00%** | 0.979 | **0.00%** |
| S-barge-in | 20 | 28 | 10.72% | 4 | 18.58% | 97.55% | 0.0 | **100%** |

**结论**：
1. 按 §6.5 筛选规则（barge-in 成功率不得降），**所有联合训练（J0/J1/J3）都不通过**；B0 保留。J3 加了 0.1 CE 也没救回 barge-in（37.8%）。
2. 单场景消融呈现“按下葫芦浮起瓢”：每个单场景实验都能把自己那类做到最好（S-incomplete 抢话 0%、S-backchannel 误打断 0%/recognition 0.979、S-barge-in 100%），但要么牺牲 backchannel（barge-in 单场景 97.6%），要么牺牲 barge-in（backchannel 单场景 0%），或者几乎无收益（S-complete）。
3. 根本矛盾：**nonidle 在 barge-in 要奖励、在 backchannel 要惩罚**；模型输入只有音频、看不到“助手正在说话”的上下文，部分 backchannel / barge-in 的区分本身存在信息不足（见训练决策文档）。加上组内相对 advantage 与固定配额 3:3:3:1，模型容易滑向“总是 idle/backchannel”或“总是 nonidle”两个退化解之一。
4. 下一步若要继续，建议改采样配额/奖励权重（例如把 barge-in 配额提到 3/10、或降低 backchannel 的误打断惩罚、或加权 CE 到相关场景），或按方案补 J1 去掉 backchannel 梯度的对照来定位贡献；这些属于改变方案设计的动作，需确认后再跑。

---

## 16. 收敛性检查、可视化与 doc_rl 后续实验（2026-12-22 17:50）

### 16.1 收敛性检查（先于画图，数字结论）

- **训练 reward**：J0/J1/J3 的 incomplete、backchannel 训练 reward 在前 ~20–30 轮快速上升并平台（J1：incomplete −0.19→+0.88、backchannel −1.06→+0.94；J3：−0.22→+0.63、−1.16→+1.46）；但 complete reward 下滑（J1 +0.07→−0.58），**barge-in reward 从 +0.50 掉到 −1.55 / −1.44 并围绕 −1 震荡、不回升**。→ 不是收敛到合理最优点，而是滑到“保守化”退化解后饱和。
- **loss**：policy 始终 ~±1e-3（接近 0）；KL 全程上升未稳定（J1 0.008→0.277、J3 0.0065→0.146、J0 0.011→0.117）；J3 的 CE **反而从 0.10 升到 0.34**（真实标签拟合变差）。
- **有效组**：active/groups 占比下降（J1 complete 0.83→0.43、incomplete 0.73→0.57、backchannel 0.83→0.50；J0 降到 0.03–0.07）→ 输出确定化、零方差组变多。
- **dev-50 → dev-100 仍在漂移**：J1 barge-in success 16.9%→24.3%（141→203 hit）、backchannel interrupt 31.8%→44.3%、incomplete interrupt 1.9%→1.2%；J0/J3 同样变化。没有平台。
- **结论**：没有收敛到稳定合理最优解；“曲线饱和”是退化解的饱和。

### 16.2 可视化

新建 `plots/` 目录：`plot_metrics.py`（读 `outputs_rl/*/metrics.jsonl` 出 PNG，CPU 即可）＋ `README.md` ＋ `figs/`（6 张图：reward 曲线、loss 曲线、active 组占比、dev 对比柱状、dev-50 vs dev-100、单场景曲线）。

### 16.3 doc_rl 中不需要改代码的实验（17:44 已启动）

| 实验 | 改动量 | 启动方式 | GPU / 输出 |
|---|---|---|---|
| J3a | 无需改代码（`SFT_ALPHA=0.3`） | EXP=J1 + SFT_ALPHA=0.3，100 轮、EVAL_STEPS=100、SAVE_STEPS=100 | GPU 2 → outputs_rl/J3a |
| J3b | 无需改代码（`SFT_ALPHA=0.5`） | EXP=J1 + SFT_ALPHA=0.5 | GPU 3 → outputs_rl/J3b |
| K1 | 无需改代码（`KL_BETA=0.05`） | EXP=J1 + KL_BETA=0.05 | GPU 2 排队（J3a 后）→ outputs_rl/K1 |
| K2 | 无需改代码（`KL_BETA=0.1`） | EXP=J1 + KL_BETA=0.1 | GPU 3 排队（J3b 后）→ outputs_rl/K2 |
| C1 | 无需改代码（`SCENE_COUNTS=3,3,3,3`，barge-in 配额 1→3） | EXP=J1 + SCENE_COUNTS=3,3,3,3 | GPU 7 → outputs_rl/C1 |

其余方向需改代码/新增代码，暂未跑：方向 C 的 reward 重构/动态采样/漏报代价；方向 D PCGrad；§6 状态-动作解耦（辅助头/上下文输入）；§4.2–4.4 的分场景概率/KL/CE/梯度冲突诊断（需新写分析脚本）；§7 新评测指标（barge-in detection/timely/false trigger、场景条件化混淆矩阵、HOLD/SPEAK/INTERRUPT 部署级指标）。

---

## 17. CE 强度消融结果（J3a / J3b，2026-12-22 19:31）

按 doc_rl 方向 A 跑的 J3a（CE=0.3）、J3b（CE=0.5），均为 100 轮、EVAL_STEPS=100、SAVE_STEPS=100（J3a: GPU2，J3b: GPU3）。

| 实验 | CE 系数 | Updates | complete/short early | complete/normal timely(5) | incomplete interrupt | backchannel interrupt | backchannel recognition | barge-in success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | — | — | 10.87% | 4 | 18.18% | 68.16% | 0.154 | 96.77% |
| J1 | 0 | 200 | 0.51% | 1 | 1.20% | 44.29% | 0.543 | 24.28% |
| J3 | 0.1 | 200 | 1.52% | 1 | 1.60% | 31.63% | 0.627 | 37.80% |
| **J3a** | 0.3 | 200 | 2.33% | 2 | 2.41% | 32.65% | 0.589 | **50.12%** |
| **J3b** | 0.5 | 200 | 3.74% | 2 | 4.41% | 38.37% | 0.540 | **62.68%** |

- 趋势：CE 0→0.1→0.3→0.5 时 **barge-in success 24.28%→37.80%→50.12%→62.68% 单调回升**，但离 B0 的 96.77% 仍差很多；
  同时 incomplete interrupt 1.20→1.60→2.41→4.41 逐步变差、backchannel interrupt 44.29→31.63→32.65→38.37 回升、recognition 0.543→0.627→0.589→0.540、complete early 0.51→1.52→2.33→3.74 变差 → 增强 CE 确实把模型拉回 B0 方向，但也把 RL 的收益让回去。
- 按 §6.5 规则（barge-in success 不得下降）**J3a/J3b 仍不通过**。
- 继续在跑：K1（KL=0.05，GPU2，19:28 启动）、K2（KL=0.1，GPU3，19:27 启动）、C1（SCENE_COUNTS=3,3,3,3，GPU7，dev-100 评测 2238/3063 进行中）。

---

## 18. C1 采样配额消融结果（barge-in 配额 1→3，2026-12-22 19:37）

C1 = J1 奖励（E+S+L，CE=0，KL=0.02）但 `SCENE_COUNTS=3,3,3,3`（barge-in 每轮从 1 提到 3，其余不变；配置文件中 experiment=J1、scene_counts=[3,3,3,3]）。100 轮、updates=200，输出 `outputs_rl/C1`。

| 实验 | complete/short early | complete/normal timely(5) | incomplete interrupt | backchannel interrupt | backchannel recognition | barge-in success |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 10.87% | 4 | 18.18% | 68.16% | 0.154 | 96.77% |
| J1（3:3:3:1） | 0.51% | 1 | 1.20% | 44.29% | 0.543 | 24.28% |
| **C1（3:3:3:3）** | 1.62% | 2 | 1.60% | 58.78% | 0.421 | **80.38%** |

- 仅把 barge-in 配额从 1/10 提到 3/10：barge-in success 从 24.28% 回升到 **80.38%**（672/836 hit），但**仍低于 B0 的 96.77%**（降 16.4pp）→ 按 §6.5 仍不通过；代价是 backchannel interrupt 44.29%→58.78%、recognition 0.543→0.421。
- 说明采样配额确实显著影响场景间平衡（barge-in 配额↑ → barge-in↑、backchannel 变差），方向正确但一个 3:3:3:3 配额不足以既保住 barge-in 又保住 backchannel。
- 待跑完：K1（KL=0.05，GPU2）、K2（KL=0.1，GPU3），截止 19:37 分别到第 7 / 12 轮。

---

## 19. KL 强度消融结果（K1 / K2）与 doc_rl 方向 A/B/C 汇总（2026-12-22 21:12）

| 实验 | 配置 | Updates | complete/short early | complete/normal timely(5) | incomplete interrupt | backchannel interrupt | backchannel recognition | barge-in success |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 基线 | — | 10.87% | 4 | 18.18% | 68.16% | 0.154 | 96.77% |
| J1 | KL β=0.02, CE=0 | 200 | 0.51% | 1 | 1.20% | 44.29% | 0.543 | 24.28% |
| **K1** | KL β=0.05, CE=0 | 200 | 0.61% | 2 | 1.20% | 37.35% | 0.605 | **40.67%** |
| **K2** | KL β=0.10, CE=0 | 200 | 0.71% | 1 | 1.34% | 38.37% | 0.585 | **34.81%** |
| J3 | CE=0.1 | 200 | 1.52% | 1 | 1.60% | 31.63% | 0.627 | 37.80% |
| J3a | CE=0.3 | 200 | 2.33% | 2 | 2.41% | 32.65% | 0.589 | 50.12% |
| J3b | CE=0.5 | 200 | 3.74% | 2 | 4.41% | 38.37% | 0.540 | 62.68% |
| C1 | SCENE_COUNTS=3,3,3,3（barge-in 1→3） | 200 | 1.62% | 2 | 1.60% | 58.78% | 0.421 | 80.38% |

**结论（doc_rl 方向 A/B/C 的无代码实验全部跑完，均不通过 §6.5）**：
- **方向 B（KL）**：β 0.02→0.05 让 barge-in 24.28%→40.67%（backchannel interrupt 44.29→37.35、recognition 0.543→0.605），但 β=0.10 又回落到 34.81% → 非单调，且均远低于 B0 96.77%。KL 加大有一点保护作用但不足以救回 barge-in。
- **方向 A（CE）**：CE 0→0.1→0.3→0.5 时 barge-in 24.28→37.80→50.12→62.68 单调回升，但 incomplete/backchannel/complete 的收益被逐步让回；到 0.5 仍低于 96.77%。CE 越大越向 B0 回归。
- **方向 C（采样配额，单变量）**：barge-in 配额 1→3（3,3,3,3）使 barge-in 24.28→80.38%，是最接近 B0 的单项改善；但 backchannel interrupt 44.29→58.78、recognition 0.543→0.421 变差，且仍低于 96.77%，不过筛选。
- 综合：单变量改动都不能同时保住 barge-in 与 backchannel/incomplete 的收益；需要文档中需要改代码的方向（C 的 reward 重构、D 的梯度冲突处理/PCGrad、§6 状态-动作解耦），或在无代码空间继续组合（如 C1 + CE/ KL 组合，属新设计）。

---

## 20. 中文数据增强 RL 阶段：数据审计与 D0/D1 启动（2026-12-22 21:35）

按 `docs_rl/261222全双工语义 VAD：下一阶段中文数据增强 RL 训练任务.md`：

### 20.1 数据审计（新脚本 `scripts/data_audit.py`，只读；输出 `outputs_rl/data_audit/`）

- `train_v3_api/train.jsonl`：437,899 条 / 15,218,231 blocks / 676.37 h；五态 token idle 4,311,801、nonidle 9,718,953、complete 431,213、incomplete 270,115、backchannel 486,149；事件 complete 431,213 / incomplete 270,115 / backchannel 146,197 / barge-in 1,151。
- `val.jsonl`：2,000 条 / 2.02 h；事件 989 / 748 / 490 / 836。
- `SemanticVAD-ZH`：2,434 条 / 48,629 blocks / 2.16 h（zh）；五态 token idle 13,051、nonidle 33,041、complete 1,990、incomplete 496、backchannel 51；标签推导事件 complete 1,990 / incomplete 496 / backchannel 13 / barge-in 0（无 screening，不用于 barge-in RL 事件）；均可按 checkpoint-1370 layout 正常 `encode_sequence`（无 -100 / 无 mask）。
- 重复：train 内重复 audio_sha256 行 10,424（unique sha 427,475）；val 内重复 2 行；**train∩val 的 sha 重叠 6 条**；SemanticVAD-ZH 与 train/val 的 sha 重叠均为 0；manifest 的 source_audio 未发现共享。
- 数据池：`outputs_rl/data_pools/README.md`；Pool C 文件 `outputs_rl/data_pools/semanticvad_zh.jsonl`（2,434 条）。Pool A/B 都是 `train_v3_api/train.jsonl`（B 为 checkpoint-1370 的原始 SFT replay）。
- 审计文件：`outputs_rl/data_audit/{source_stats,state_stats,event_stats,length_stats,duplicate_report}.json`、`data_audit.md`。

### 20.2 D0 / D1（不改代码，已启动，21:35）

| 实验 | 配置 | GPU / 输出 |
|---|---|---|
| **D0** | 复现 C1：`SCENE_COUNTS=3,3,3,3`、无 CE、KL 0.02；EVAL_STEPS=50、SAVE_STEPS=50 | GPU 2 → outputs_rl/D0 |
| **D1** | 同上 + `SFT_ALPHA=0.1`（CE 用 Pool B replay，即 `train.jsonl` 的 `data.supervised`） | GPU 3 → outputs_rl/D1 |

### 20.3 需要改代码、暂未跑

- **D2**（`CE = (1−λ)·CE_Replay + λ·CE_SemanticVAD-ZH`, α=0.1, λ=0.1）：需要改 `soulx_rl/train.py` 增加第二个 CE 数据源与 λ 混合（新增 `--ce-data2`、`--ce-lambda`，CE 分支分别采样/计算并加权；记录 `ce_replay`、`ce_sem`）；`soulx_rl/data.py` 需要用同一 Dataset 加载 `outputs_rl/data_pools/semanticvad_zh.jsonl`（2,434 条）. 需确认后再改。
- 第六步新增诊断（reward 方差、advantage 均值/方差、五态熵/概率、分数据源 CE loss/梯度范数等）同样需要新增日志代码。
- D3（配额 3:3:4:2）、D4（α=0.3）等第二阶段实验按该计划待 D0–D2 结果后再定（D3/D4 本身可通过 `SCENE_COUNTS`/`SFT_ALPHA` 跑，不需改代码）。

---

## 21. 中文数据增强 RL 阶段：D0 / D1 结果（2026-12-23 00:05）

- D0（GPU 2，21:35→23:49，exit 0）与 D1（GPU 3，21:35→23:51，exit 0）均完成 100 轮、updates=200；日志已归档 `outputs_rl/logs/rl_D0.log`、`rl_D1.log`；产物 `outputs_rl/D0/`、`outputs_rl/D1/` 齐备 `config.json`、`metrics.jsonl`、`dev-50.jsonl`、`dev-100.jsonl`、`state-50/`、`state-100/`、`final/`。
- 已用新增独立脚本 `scripts/experiment_report.py` 为 D0/D1 生成各自 `metrics.json`（最新 dev 汇总，与 B0/metrics.json 同结构）与 `experiment_report.md`（配置、训练动态、dev 表、§6.5 判定、逐事件配对）；未改训练代码。

### 21.1 D0 = C1 精确复现

- D0 配置与 C1 唯一差别：`eval_every=save_every=50`（C1 为 100）；其余完全一致（experiment=J1、scene_counts=[3,3,3,3]、rounds=100、seed=42、accumulation=48、sft_alpha=0、kl_beta=0.02）。
- 比对：`outputs_rl/D0/dev-100.jsonl` 与 `outputs_rl/C1/dev-100.jsonl` **字节级完全相同**（985,400 bytes）；`metrics.jsonl` 除 D0 在 round 49 多记录一份中间 dev 外，逐轮所有数值字段一致（updates=200、末轮 KL=0.3483、BI/reward 等）。
- 结论：D0 复现 C1 成功，结果与 C1 相同（complete/short early 1.63%、complete/normal timely 2/5、incomplete interrupt 1.60%、backchannel interrupt 58.78%、recognition 0.421、barge-in success 80.38%）→ 不通过 §6.5。

### 21.2 D1（C1 + Replay CE α=0.1）结果

| 指标 | B0 | C1 / D0 | D1 dev-50 | D1 dev-100 |
|---|---:|---:|---:|---:|
| complete/short early | 10.87% (107/984) | 1.63% (16/984) | 1.42% (14/984) | 1.32% (13/984) |
| complete/normal timely (/5) | 4 | 2 | 3 | 2 |
| incomplete interrupt | 18.18% (136/748) | 1.60% (12/748) | 2.14% (16/748) | 1.20% (9/748) |
| backchannel interrupt | 68.16% (334/490) | 58.78% (288/490) | 53.06% (260/490) | 47.96% (235/490) |
| backchannel recognition | 0.154 | 0.421 | 0.421 | 0.467 |
| backchannel idle | 0.209 | 0.0156 | 0.0586 | 0.0642 |
| barge-in success | 96.77% (809/836) | 80.38% (672/836) | 66.99% (560/836) | **58.85% (492/836)** |
| §6.5 | 基线 | 不通过 | — | 不通过（barge-in 降 37.9pp） |

- 训练动态（D1 vs D0/C1）：KL 后 10 轮均值 0.164 vs 0.309（全程 0.131 vs 0.198）；policy ≈ −0.0006；CE 从 0.102（前 10 轮）升到末轮 0.375（均值 0.268，真实 replay 拟合也在变差，与 J3 同趋势）；valid_groups 后 10 轮 5.4 vs 6.5；BI/reward 后 10 轮 −0.043（D0 +0.513，末轮 −0.633 vs D0 +0.117）；BC/reward 后 10 轮 +0.938（D0 +0.141）。Active 占比（全轮）：complete 0.547、incomplete 0.740、backchannel 0.540、barge-in 0.493（D0：0.620/0.747/0.560/0.400）。
- 逐事件配对（D1 dev-100 vs C1 dev-100）：backchannel interrupt→safe 62、safe→interrupt 9（reward 改善 75 / 退化 35，平均 +0.526）；barge-in hit→miss 224、miss→hit 44（退化 233 / 改善 139，平均 −0.945）；incomplete reward 改善 58 / 退化 158，平均 −0.056；complete 改善 95 / 退化 118，平均 −0.002。相对 B0：barge-in hit→miss 320、miss→hit 3，平均 −1.899。
- dev-50 → dev-100：barge-in 66.99%→58.85% 继续下降（hit→miss 68）；backchannel interrupt 53.06%→47.96% 继续改善。D1 训练方向仍是“牺牲 barge-in 换 backchannel/incomplete”，Replay CE α=0.1 只减缓了 KL 漂移，没有扭转该方向。
- 结论：D1 相对 C1/D0 在 backchannel（47.96% vs 58.78%，recognition 0.467 vs 0.421）、incomplete（1.20% vs 1.60%）、complete/short early（1.32% vs 1.63%）上改善，但 **barge-in success 从 80.38% 进一步降到 58.85%**（B0 96.77%）→ 不通过 §6.5，不得设为新基线。

### 21.3 筛选与后续

- D0、D1 均不通过 §6.5（barge-in 不得下降）；第二阶段 D3（3,3,4,2）/ D4（α=0.3）按计划暂不启动。
- D2（Replay+SemanticVAD-ZH 混合 CE，α=0.1、λ=0.1）与第六步诊断日志仍需改代码（`soulx_rl/train.py`/`data.py`）；按计划“未经确认不得修改”暂未实施，待用户确认。
- 指标勘误：B0 complete/short early 精确值为 107/984 = **10.87%**（此前多处写成 10.82%，已在本日志与汇总文档更正）。

### 21.4 D0 / D1 收敛性检查（2026-12-23 09:30）

- **D0（= C1）未收敛**：KL 前 10 轮 0.006 → 后 10 轮 0.309（末轮 0.348，全程均值 0.197），末 12 轮在 **0.161~0.803** 摆动；barge-in reward 末 12 轮 **−0.72~1.00** 震荡；后 10 轮 active 占比 complete 0.700 / incomplete 0.633 / backchannel 0.600 / barge-in 0.233（barge-in 大量零方差组）；dev-50→dev-100：barge-in 70.69%→80.38%、complete short early 0.30%→1.63%、backchannel interrupt 59.80%→58.78%，仍在漂移（与 §16.1 对 C1 的判断一致）。
- **D1 未收敛**：KL 前 10 轮 0.006 → 后 10 轮 0.164（末轮 0.221，全程均值 0.131），末 12 轮 **0.074~0.501**；CE 前 10 轮 0.102 → 后 10 轮 0.319（末轮 0.375，最小 0.046 最大 0.969），未下降；barge-in reward 末 12 轮 **−2.28~1.00**（末轮 −0.633）；后 10 轮 active 占比 complete 0.500 / incomplete 0.533 / backchannel 0.333 / barge-in 0.433；dev-50→dev-100：barge-in 66.99%→58.85%、backchannel interrupt 53.06%→47.96%、incomplete interrupt 2.14%→1.20%，继续漂移。
- 结论：D0/D1 都没有收敛到稳定合理最优解；D1 的 Replay CE 降低了 KL（后 10 轮 0.164 vs D0 0.309）但 CE 自身上升、barge-in 在 dev-50→100 继续下滑，属于“较慢的退化漂移”，不是收敛。
- 全部 15 个实验（B0、J0、J1、J3、J3a、J3b、K1、K2、C1、D0、D1、S-complete、S-incomplete、S-backchannel、S-barge-in）的收敛性汇总表见 `docs_rl/261222_RL实验结果归类汇总.md` §2.9：**没有任何实验收敛到稳定可用最优解**；J3a/J3b/K1/K2/C1/D0/D1 的 KL 均无平台，J0 大量零方差组，S-backchannel/S-barge-in 为退化饱和，S-complete/S-incomplete 仅 20 轮诊断。

---

## 22. D2 代码改动与启动（2026-12-23 09:47）

### 22.1 代码改动（用户确认后实施）

- `soulx_rl/train.py`：
  - 新增 `--ce-data2`（第二 CE 数据文件）与 `--ce-lambda`（默认 0；校验范围 [0,1]，且 λ>0 时必须 `sft_alpha>0` 并提供 ce-data2）。
  - 当 `sft_alpha>0` 且 `ce_lambda>0` 时加载第二个 `Dataset(args.ce_data2, manifest=None, ...)`（本次为 `outputs_rl/data_pools/semanticvad_zh.jsonl`）。
  - CE 微步：分别从主 Dataset 抽 replay 行、从第二 Dataset 抽 SemanticVAD-ZH 行，`ce = (1−λ)·ce_replay + λ·ce_sem`，`objective = α·ce`；记录 `ce`、`ce_replay`、`ce_sem`、`ce_replay_grad`、`ce_sem_grad`（用 `torch.autograd.grad(retain_graph=True)` 单独求两个 CE 分支的参数梯度 L2 范数，不改变主目标反传；仅 ce2 启用时计算，λ=0 路径保持原行为）。
  - 每轮诊断：各场景 `reward_var`（用 reward² 累积减均值²）、`adv`（advantage 均值）、`adv_var`、`active_frac`（active 组数/该场景组数）、`entropy` 与五态概率 `prob_idle/prob_nonidle/prob_complete/prob_incomplete/prob_backchannel`（分场景及全局加权概率，`state_entropy` 为全局概率的熵）。
  - 新增参数进入 `config.json`/resume contract。
- `soulx_rl/policy.py`：
  - `rollout(..., return_stats=False)` 可选返回每步五态平均概率与平均熵；`collect(..., diagnose=False)` 可选把 `probs`、`entropy` 附在每条轨迹上。默认关闭，评测与既有调用不变。
- `soulx_rl/loss.py`、`soulx_rl/data.py`：未改动（`supervised_loss` 已对五态稠密标签逐块算 NLL；Pool C 已验证可被同一 `Dataset`/`encode_sequence` 对齐加载）。
- 验证：`python -m pytest tests/test_rl -q` → 7 passed；tiny 模型端到端 D2 路径测试通过（`ce_replay>0`、`ce_sem>0`、`ce=(1−λ)ce_replay+λce_sem`、概率和为 1、梯度范数有限、updates=1）。

### 22.2 D2 启动

- 2026-12-23 09:47 在 **GPU 2** 启动：`EXP=J1 SCENE_COUNTS=3,3,3,3 ROUNDS=100 GROUP_SIZE=4 UPDATE_EPOCHS=2 KL_BETA=0.02 SFT_ALPHA=0.1 EVAL_STEPS=50 SAVE_STEPS=50 OUTPUT_DIR=outputs_rl/D2 bash launch_rl.sh --ce-data2 outputs_rl/data_pools/semanticvad_zh.jsonl --ce-lambda 0.1`；日志 `/tmp/rl_D2.log`（完成后归档 `outputs_rl/logs/rl_D2.log`）。
- 启动确认：主数据事件池 complete 431,213 / incomplete 270,115 / backchannel 146,197 / barge-in 1,151；ce data2 rows 2,434、事件 complete 1,990 / incomplete 496 / backchannel 13 / barge-in 0；config 中 `sft_alpha=0.1`、`ce_lambda=0.1`、`accumulation=49`；GPU 2 约 14.9GB / 32%，第 1 轮 metrics 已写出（`ce≈…`、`ce_replay`、`ce_sem`、`ce_replay_grad`、`ce_sem_grad`、`state_entropy`、`prob_*` 等字段已出现）。
- 预计耗时与 D0/D1 相近（约 2 小时 20 分，另加每轮两次 CE 梯度范数反传的小开销），结果待完成后写入 §23 与汇总文档。

---

## 23. D2 最终结果与系统排查报告（2026-12-23 12:10）

- D2 于 2026-12-23 12:09 完成（exit 0，100 轮、updates=200）；产物 `outputs_rl/D2/{dev-50.jsonl,dev-100.jsonl,final/,state-50/,state-100/}` 齐备；日志 `/tmp/rl_D2.log`。
- D2 dev-100：complete short early 19/984=1.93%，normal timely 3/5，incomplete interrupt 18/748=2.41%（pause15/speech3），backchannel interrupt 258/490=52.65%、recognition 0.4136、idle 0.0753，barge-in 599/836=71.65% → **不通过 §6.5**（barge-in 低于 B0 96.77% 与 C1/D0 80.38%）；dev-50→100：early 2.44→1.93%、incomplete 3.07→2.41%、backchannel 49.59→52.65%（变差）、barge-in 64.95→71.65%。训练末轮 KL=0.1570、CE=0.3090（ce_replay=0.3365 上升，ce_sem=0.0614 下降），未收敛。
- 系统排查报告与结构化结果：`outputs_rl/system_audit_20261223/AUDIT_REPORT.md`、`structured_findings.json`、`audit_manifest.json`（本次只读排查，新增诊断均 CPU，不改参数/不占 GPU）；排查确认数据全为 block_proxy 且缺 `label_sources/rl_events/decision_ms/duration_ms`、val 为 `converted.jsonl` 尾部切分导致 BI 来源/语言与 train 显著不同、D1 概率塌缩至 backchannel、整轮零方差会跳过 CE 等。
