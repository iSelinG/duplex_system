# 五态语义 VAD 强化学习系统排查报告

- 排查时间：2026-12-23（UTC），D2 于 12:09 完成。
- 工程绝对路径：`/data/s00930307/2012_training/rl-training-20261222`。
- 排查边界：只读检查训练代码、配置、原始数据、实验产物与已有评测文件；未修改任何现有训练代码、配置、原始数据或实验产物，未启动新的正式训练、未覆盖 checkpoint。新增诊断脚本与结果全部写入 `outputs_rl/system_audit_20261223/`。D2 在排查期间自然完成（未中断）。
- 所有新增诊断均在 **CPU** 上运行（8 张 GPU 均被占用，GPU2 为 D2，其余被其他进程占用），因此没有与 D2 争抢 GPU、没有修改任何模型参数。
- 标注约定：【已确认】= 由现有文件/代码/新诊断实际结果确认；【推测】= 由结果推断但未证实；【无法判断】= 当前无证据或数据缺失。

## 1. 一页结论

### 1.1 已确认的问题

1. **【已确认】所有已完成的联合训练与中文增强实验都不通过 §6.5 筛选，核心是 barge-in 成功率下降。** B0（checkpoint-1370）在 val 3,063 事件上 barge-in 为 809/836=96.77%；J1 203/836=24.28%，J3 316/836=37.80%，C1/D0 672/836=80.38%，D1 492/836=58.85%，D2 最终 dev-100 为 599/836=71.65%。C1/D0 最好但 barge-in 仍比 B0 低 16.4pp；D1 相对 C1 在 backchannel/incomplete 上改善，却把 barge-in 从 80.38% 进一步降到 58.85%。所有实验均未设置为新基线。
2. **【已确认】D1 出现了明确的“几乎总输出 backchannel”退化。** 固定子集概率诊断（CPU、每场景 48 事件）：D1 在 Complete 事件 anchor 处 P(complete) 均值仅 0.0028（B0 0.4876、J1 0.0142、C1 0.0179）；在 Backchannel 语义区间 P(backchannel)=0.8014、P(nonidle)=0.1833（B0 为 0.2022 / 0.6530）；在 Barge-in 语义区间 P(backchannel)=0.9138、P(nonidle)=0.0747（B0 为 0.1666 / 0.7909）。B0 正确 → D1 错误的 barge-in 事件 320 条中，320/320 都在语义区间预测了 backchannel（无 nonidle）。J1/C1 则在 Backchannel 与 Barge-in 两个区间都高度输出 nonidle（J1: 0.9263 / 0.9645；C1: 0.9187 / 0.9640），导致 backchannel 误打断高而 barge-in 相对好；BC 与 BI 的 nonidle 需求相反这一机制在概率层面得到直接证据。
3. **【已确认】训练数据与事件目前全部是 block_proxy，没有真实毫秒事件边界，也没有真实助手播放/停声记录；`label_sources`、`rl_events`、`decision_ms`、`duration_ms` 字段在 train/val 行与 manifest 中都不存在。** `soulx_rl/events.py` 的 `label_sources` 缺失时 `sources=[None]*n`，`trusted()` 对所有块恒为 True；因此当前“可信/未知标签”无法区分，事件是自动标签推导，不是人工核对的真实事件标注。现有数据中没有可计算 barge-in P90 毫秒时延或系统停声时延的数据。
4. **【已确认】验证集 Complete 严重偏 short：val 989 个 Complete 中 984 个 short、仅 5 个 normal；train 431,213 个 Complete 中 383,150 short（88.86%）、48,063 normal。** short 的代码条件（block_proxy）是 `stop - anchor <= 5`，不是“剪辑在 Complete 后只剩 <=5 块”：train short 事件中 151,809/383,150（39.6%）在 anchor 之后还有 >=5 个块，val short 中 323/984（32.8%）还有 >=5 块。因此 val normal Complete 5 个上的 timely（如 4/5→2/5）没有统计可靠性。
5. **【已确认】J0 的 Complete short 奖励在 `semantic_weight=0, time_weight=0` 时大量退化为常数 0。** `reward.score` 对 short 非 early 给 `E=0`，`S` 仍计算但被 `semantic_weight=0` 乘掉，`L=0`；四条轨迹同为 0 时 `std=0` → `active=False` 整组被跳过。J0 因此有 28 个 round 的 `valid_groups=0`，总 updates=144（计划 200），这是“零方差组饱和”的直接机制；S-backchannel 有 2 个零有效轮、S-barge-in 有 6 个。
6. **【已确认】整个 RL 批次全为零方差组时 CE 也被跳过。** `soulx_rl/train.py` 的 `if total:` 包住整个 `update_epochs` 循环（含 `j == slots` 的 CE 微步）；`total=0` 时既不 backward CE 也不 optimizer.step，updates 不增加、学习率日程也不前进。J0 28 轮、S-backchannel 2 轮、S-barge-in 6 轮实际发生了整轮跳过；J1/J3/J3a/J3b/K1/K2/C1/D0/D1/D2 的 `zero_valid_rounds=0`，所以这些实验没有实际丢失 CE step，但小数据/单场景实验会触发。
7. **【已确认】D0 精确复现 C1。** 两者 `config.json` 仅 `out/eval_every/save_every` 不同；`D0/dev-100.jsonl` 与 `C1/dev-100.jsonl` 字节相同（985,400 bytes，3,063 事件）；`metrics.jsonl` 逐轮数值一致（D0 仅多 round 49 中间 dev）。
8. **【已确认】当前代码不是原始 zip 代码，且各实验未保存代码快照。** 无 git 仓库；当前 `soulx_rl/train.py`、`soulx_rl/policy.py` 于 2026-12-23 09:44 被修改（D2 混合 CE 与诊断日志），与原始 zip 哈希不同；其余 `events.py/reward.py/loss.py/evaluation.py/data.py` 与 zip 相同。D2 于 09:47 启动，使用修改后代码；此前所有实验（除 D2）在修改前完成，但没有每实验代码快照/hash，无法逐实验核验，只能记录当前与 zip 两版哈希。
9. **【已确认】所有实验都是单卡（world=1, zero_stage=0, DeepSpeed 未启用），无 resume。** 所有存在 `config.json` 的 15 个实验配置中 `resume` 均为 null；`B0` 没有 `config.json`（只有 `baseline.jsonl` 与 `metrics.json`）。多卡/DeepSpeed 路径在当前运行中没有实际验证。
10. **【已确认】虚拟测验（CPU）确认 old logp 与 replay 重算 logp 数值一致到 BF16/FP32 误差量级**：在 checkpoint-1370 上取 4 个真实 val Backchannel 事件、27 个动作位，`old` 与同模型 replay 的绝对差均值 3.48e-7、最大 4.41e-6、最小 0；训练运行本身未记录该误差分布。
11. **【已确认】D2 最终结果（12:09 完成）**：dev-100 early 19/984=1.93%，complete/normal timely 3/5，incomplete interrupt 18/748=2.41%，backchannel interrupt 52.65%、recognition 0.414、idle 0.0753，barge-in 599/836=71.65%；不通过 §6.5。dev-50→100：early 2.44→1.93%、backchannel interrupt 49.59→52.65% 变差、incomplete 3.07→2.41% 改善、barge-in 64.95→71.65% 回升但未到 C1/D0 的 80.38%。训练末轮 KL=0.1570、CE=0.3090（ce_replay=0.3365 上升，ce_sem=0.0614 下降），未收敛。
12. **【已确认】SFT 与 RL CE 的差异/相同点**：SFT 使用 `soulx_swift.loss.state_loss` 对 causal shift 后的五态标签计算逐块 CE（当前 checkpoint `soulx_loss` 全为默认 1.0/0/0/1.0，等价于普通 CE，除 -100 mask 外）；RL CE 使用 `soulx_rl.loss.supervised_loss`，把真实五态序列作为 teacher-forcing 动作回放，`F.nll_loss` 逐块均值（当前数据无 masked 块，`block_loss_mask` 全 1、`label_completion=dense`）。两者都只对五态目标计算、使用未 shift 标签并在模型侧做一次 causal shift；RL 侧按 clip 平均（不是全局 token 归一化），且 CE 的 `replay` 默认 temperature=1.0（当前实验温度都是 1.0，无实际差异）。
13. **【已确认】离线 state_head 梯度诊断（CPU，未执行 optimizer.step，未改参数）显示 CE 梯度量级在 C1/D1 上明显大于策略/KL 的 weighted 梯度，且 BC/BI 梯度余弦在小样本下方向不稳定。** C1 CE mix weighted范数 7.13 vs BC 策略 weighted 2.65 / BI 3.24、KL weighted 0.71；D1 CE mix weighted 5.49 vs BC 策略 8.75 / BI 2.11、KL weighted 0.20。余弦均值/范围见 §7。有效样本极少（每 checkpoint 仅 4 个 batch×seed 组合、部分 run 无 active 组），不能据此下“整体训练梯度冲突”结论。

### 1.2 高优先级怀疑（有较强证据但未最终证实）

- **【推测】Backchannel 与 Barge-in 的奖励对 nonidle 的要求相反，整条轨迹共用同一 advantage，导致模型在“总输出 backchannel”与“在 backchannel/barge-in 都输出 nonidle”之间滑落。** 证据：D1 概率塌缩到 backchannel、J1/C1 两区间都高 nonidle；J1→J3b 的 CE 增大只是把 barge-in 往回拉（barge-in 24.28→62.68）却牺牲其余场景；单场景 S-backchannel barge-in=0%、S-barge-in backchannel interrupt=97.55%。但当前没有对训练时完整 batch 梯度的因果验证。
- **【推测】CE 系数 α=0.1 在 state_head 上可能仍明显主导策略梯度（C1/D1 上 CE weighted 范数大于策略 weighted 范数）；KL β=0.02 的 state_head weighted 范数较小。** 需要全参数/backbone 层的多 batch 诊断才能确认，且当前诊断仅 state_head、4 样本组、2 seeds。
- **【推测】val 是 `converted.jsonl` 尾部非分层切分，来源/语言分布与 train 显著不同，尤其 barge-in：train barge-in 事件 794/1151（69.0%）为英文，val barge-in 571/836（68.3%）为中文；val 中 836 个 barge-in 事件来自 SID-Bench-zh 433、Full-Duplex-Bench 155、SoulX-Eval-zh 125 等，train 中主要来自 SID-Bench-en 581、SID-Bench-zh 260、multi-stream-en 213。** 这会使 val 的 barge-in 成功率并不能代表 train 所覆盖的英文 barge-in 总体；已确认来源分布差异，未确认它对指标差异的量化贡献。
- **【推测】当前 J3/J3a/J3b/D1 的 CE 自身在训练中升高（J3 0.102→0.336、J3a 0.100→0.233、J3b 0.099→0.206、D1 0.102→0.319 后10轮）说明 CE 并未有效把模型拉回 SFT 分布；真实原因可能是随机抽到高分异 clip 或策略漂移导致的 CE 上升，无法仅据现有日志区分。**
- **【推测】Complete short 样本中大量事件在 anchor 后仍有 idle/nonidle，`short` 的 `stop-a<=5` 定义把“Complete 后很快遇到下一个非 idle（N/BC/C）或剪辑结束”与“Complete 后只有很少块”混在一起；可能引入训练/评测分布偏差。现有数据只支持标签层面的尾部状态统计，无法验证声学内容。**

### 1.3 当前没有证据 / 无法判断

- **【无法判断】** 真实毫秒时间下的 barge-in 成功率/检测时延/系统停声时延：数据无 `rl_events`/`decision_ms`/`duration_ms`，全部事件为 block_proxy；没有系统级播放/停声记录评测。
- **【无法判断】** 自动提取事件的人工准确率：未找到人工核对后的准确率统计文件（`audit/relabel_1block_100` 只有 100 条待听样例与 README，没有标注结果/准确率）；`label_sources` 缺失使可信/未知来源不可区分，不能把自动提取结果称为真实事件标注。
- **【无法判断】** Complete 尾部到底是真实静音、用户后续语音还是音频截断：只能用五态标签与 `endpoint_silence_blocks`（全部=1）描述尾部标签；没有回听结果，不能确定声学原因。
- **【无法判断】** 多卡/DeepSpeed 下梯度是否被重复平均/放大：所有实验都 `world=1, zero_stage=0`，无多卡实测对照；只能做代码级静态检查（见 §9），未验证。
- **【无法判断】** 每个实验运行时的精确代码哈希：配置中无代码 hash/commit，实验目录无代码快照；D0/C1 可复现、D2 用当前代码可由配置时间和 diff 证明，其余只能写“无法核验”。
- **【无法判断】** 训练运行时每轮 old logp 与 replay logp 的误差分布：现有 metrics 无此日志；只在 checkpoint-1370 上用 CPU 做了 4 事件/27 动作位探针（见 §9），不能替代完整训练过程。
- **【无法判断】** 对话/说话人级数据泄漏：manifest 无 speaker/dialogue ID，`source_group_id` 每个 clip 唯一（train 437,899 / val 2,000 个不同值），只能按 `source_audio`/`audio_sha256` 检查（train∩val source_audio=0，audio_sha=6）。
- **【无法判断】** 全量 3,063 事件上的五态概率分布：本报告概率诊断使用每场景固定 48 事件子集（CPU，无 GPU 空闲），全量贪心动作/混淆/逐事件结果来自已保存 dev 文件；S-backchannel/S-barge-in 的概率未重新前向。

## 2. 代码与实验版本表

### 2.1 环境、版本、运行状态

- Git：`git rev-parse` 失败 → **不是 git 仓库**；无分支/HEAD/未提交修改概念。
- Python 3.11.15；PyTorch 2.10.0+cu128（CUDA 12.8）；Transformers 4.57.6；Accelerate 1.12.0；DeepSpeed 0.19.2；matplotlib 3.11.1（解释器 `/data/s00930307/conda_envs/vllm_qwen_92/bin/python`）。
- GPU：8 × NVIDIA H200，单卡 143,771 MiB。排查时全部 GPU 有计算进程占用；GPU 2 为 D2（约 27–28 GiB，99% 利用率，PID 2791151），其余 GPU 由其他任务占用。
- 运行进程：D2 训练进程（`python -m soulx_rl.train ... --ce-data2 outputs_rl/data_pools/semanticvad_zh.jsonl --ce-lambda 0.1`）在排查开始时运行，2026-12-23 12:09 完成（exit 0）；无其他本工程训练进程。
- D2：最终 dev-100 已完成（3,063 行），`outputs_rl/D2/final/`、`state-50/`、`state-100/` 已生成；结果见 §1.1/§10。
- 缺失文件：`outputs_rl/B0/config.json` 不存在（B0 只有 `baseline.jsonl` 和 `metrics.json`）；无各实验代码快照；原始 zip `/data/s00930307/2012_training/rl-training-20261222.zip` 存在。

### 2.2 所有实验实际配置（来自各实验 `config.json`，非当前默认）

**所有训练实验的共同设置（已核对 config 字段，B0 除外）**：初始 checkpoint `/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/out_2ep/checkpoint-1370`；train `/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/train.jsonl`；val `.../val.jsonl`；manifest `.../manifests/v3_api_ready.jsonl`（train/val manifest 同文件）；`lr=1e-6`；`weight_decay=0.01`；`warmup_ratio=0.05`；`max_grad_norm=1.0`；`clip_epsilon=0.2`；`temperature=1.0`；`group_size=4`；`update_epochs=2`；`max_length=640`；`seed=42`；`attn_impl=sdpa`；`cpu=false, ref_cpu=false`；`soulx_history={}`（RL `load_model` 强制清空历史扰动，`bc_boundary_extend` 未启用）；`world=1, zero_stage=0`（无 DeepSpeed）；`resume=None`。

| 实验 | scene_counts（C/I/BC/BI） | 轮数 | 实际 updates | CE α | KL β | eval/save | accumulation（slots+CE） | 输出目录 |
|---|---|---:|---:|---:|---:|---|---:|---|
| B0 | — | — | — | — | — | — | — | `outputs_rl/B0/`（无 config） |
| J0 | 3,3,3,1 | 100 | 144 | 0 | 0.02 | 50/50 | 40 | `outputs_rl/J0/` |
| J1 | 3,3,3,1 | 100 | 200 | 0 | 0.02 | 50/50 | 40 | `outputs_rl/J1/` |
| J3 | 3,3,3,1 | 100 | 200 | 0.1 | 0.02 | 50/50 | 41 | `outputs_rl/J3/` |
| J3a | 3,3,3,1 | 100 | 200 | 0.3 | 0.02 | 100/100 | 41 | `outputs_rl/J3a/` |
| J3b | 3,3,3,1 | 100 | 200 | 0.5 | 0.02 | 100/100 | 41 | `outputs_rl/J3b/` |
| K1 | 3,3,3,1 | 100 | 200 | 0 | 0.05 | 100/100 | 40 | `outputs_rl/K1/` |
| K2 | 3,3,3,1 | 100 | 200 | 0 | 0.10 | 100/100 | 40 | `outputs_rl/K2/` |
| C1 | 3,3,3,3 | 100 | 200 | 0 | 0.02 | 100/100 | 48 | `outputs_rl/C1/` |
| D0 | 3,3,3,3 | 100 | 200 | 0 | 0.02 | 50/50 | 48 | `outputs_rl/D0/` |
| D1 | 3,3,3,3 | 100 | 200 | 0.1 | 0.02 | 50/50 | 49 | `outputs_rl/D1/` |
| D2 | 3,3,3,3 | 100 | 200 | 0.1 | 0.02 | 50/50 | 49 | `outputs_rl/D2/` |
| S-complete | 10,0,0,0 | 20 | 40 | 0 | 0.02 | 20/20 | 40 | `outputs_rl/S_complete/` |
| S-incomplete | 0,10,0,0 | 20 | 40 | 0 | 0.02 | 20/20 | 40 | `outputs_rl/S_incomplete/` |
| S-backchannel | 0,0,10,0 | 20 | 36 | 0 | 0.02 | 20/20 | 40 | `outputs_rl/S_backchannel/` |
| S-barge-in | 0,0,0,10 | 20 | 28 | 0 | 0.02 | 20/20 | 40 | `outputs_rl/S_barge_in/` |

- 每轮轨迹槽位 = `group_size × Σscene_counts`：常规 3:3:3:1 为 40，C1/D0/D1/D2 为 48，S-* 为 40；实际进入 loss 的是 active 组的轨迹（inactive 组用 dummy 零损失补位）。每 update epoch 的 CE 微步：无 CE 为 0；J3/J3a/J3b/D1 为 1 条 Pool B 真实 clip；D2 为 1 条 Pool B +1 条 Pool C（按 λ=0.1 加权）各 1 条；每轮 `update_epochs=2` 所以每轮 2（D2 为 4）个 CE clip 抽样。
- CE 数据来源与抽样：J3/J3a/J3b/D1 = Pool B（`train.jsonl`），`data.supervised(seed)` 用 `random.Random(seed).choice(self.rows)` 随机抽整条 clip，`seed=args.seed+updates*world+process_index`；D2 增加 Pool C `outputs_rl/data_pools/semanticvad_zh.jsonl`，同法抽取并混合 `ce=(1-λ)ce_replay+λce_sem`。
- 额外数据池：仅 D2 使用 Pool C；其他实验只使用 Pool A（train.jsonl）和 Pool B（同一份 train 的 CE）；val 只用于评测。
- 学习率日程：代码没有 scheduler 对象，每 update epoch 前手动设置 `lr = args.lr * mult`，其中 `planned = rounds*update_epochs`，`warm = ceil(warmup_ratio*planned)`，`mult=(updates+1)/warm`（warmup 阶段）否则 `(planned-updates)/max(1,planned-warm)`。100 轮×2 epochs 时 planned=200、warm=10；S-* 为 planned=40、warm=2。因此把 100 轮改成 10/20/40 轮会同时改变 warmup 长度和衰减总长度，**不能直接保持可比**（见 §11）。实际 lr 记录：常规实验首轮末 lr=2e-7、末轮 lr=5.26e-9；S-* 首轮 1e-6/末轮约 2.63e-8（S-backchannel/S-barge-in 因跳轮末值不同）。
- 代码版本核验：见 2.3。

### 2.3 代码哈希与逐实验可核验性

无 git，无 per-experiment 代码快照。原始 zip 中 `soulx_rl/*.py`（zip 根目录 `duplex_system-codex-rl-training-20261222/`）与当前文件哈希：

| 文件 | 原始 zip sha256（前16位） | 当前 sha256（前16位） | 是否相同 |
|---|---|---|---|
| `__init__.py` | `60dc6f9432950a45` | `60dc6f9432950a45` | 同 |
| `data.py` | `95d21e662c9e02ba` | `95d21e662c9e02ba` | 同 |
| `evaluation.py` | `8192e176ddc9e64e` | `8192e176ddc9e64e` | 同 |
| `events.py` | `4160bc7d4db42741` | `4160bc7d4db42741` | 同 |
| `loss.py` | `11bc62f1147f5395` | `11bc62f1147f5395` | 同 |
| `policy.py` | `65c5e8bab9f02ac6` | `9431efdac2731b1a` | **不同（D2 诊断改动）** |
| `reward.py` | `7d7c5ee2e42d36fa` | `7d7c5ee2e42d36fa` | 同 |
| `train.py` | `f3dea81810455869` | `cbecfc025295d19c` | **不同（D2 混合 CE/诊断改动）** |

`train.py`、`policy.py` 的 mtime 为 2026-12-23 09:44:09；D2 于 09:47 启动（`outputs_rl/D2/config.json` mtime 09:47:28），D0/D1/C1 等均在 12-22 完成（C1 17:47、D0 21:35、D1 21:35、D2 09:47）。因此 **D2 使用当前修改后代码**；其余实验只能推断使用修改前（原始 zip）代码，配置中无 hash/commit，逐实验均标记 **无法核验（no snapshot）**；C1/D0 的字节级复现额外证明两者训练代码一致。
完整哈希：`60dc6f94…` 等见 `structured_findings.json` / `audit_manifest.json`。

### 2.4 指定的重点核验项

1. **所有实验都从 checkpoint-1370 重新开始**：是，所有 15 个有 config 的实验 `model` 都是同一路径；B0 无 config，但 `baseline.jsonl` 来自 checkpoint-1370 的评测。
2. **C1 vs D0**：config 仅 `out/outputs_rl/C1→D0`、`eval_every/save_every 100→50` 不同；`dev-100.jsonl` 字节相同；`metrics.jsonl` 除 D0 round49 多一个 `dev` 字段外逐轮数值一致（共100轮、updates=200）；D0 确实复现 C1。
3. **J0/J1/J3/C1/D1 是否用同版本 events.py/reward.py/policy.py/loss.py/train.py/evaluation.py**：无代码快照 → **无法逐实验核验**；可以确认当前 `events.py/reward.py/loss.py/evaluation.py` 与 zip 同，`policy.py/train.py` 当前已为 D2 改动；D0/C1 的复现说明二者在 6 个文件上的行为一致；J0/J1/J3/D1 没有独立快照。
4. **D1 的 Replay CE 与 J3 CE**：实现相同（`data.supervised` 从同一 `train.jsonl` 随机抽真实 clip → `supervised_loss` 的 teacher-forcing 五态 NLL，α=0.1，每 update epoch 每进程 1 条 CE clip，无 CE 权重差别）；差在 RL 配额/累积：J3 3:3:3:1、accumulation=41；D1 3:3:3:3、accumulation=49；两者 rounds=100/updates=200、seed=42；CE 抽样种子随 `updates` 与配置而变。
5. **D2 相比 D1 改动**：代码 `soulx_rl/train.py` 新增 `--ce-data2`/`--ce-lambda`、ce2 Dataset、`ce=(1−λ)ce_replay+λce_sem`、分源 CE loss 与 `torch.autograd.grad` 独立梯度范数、每轮 reward方差/advantage/active_frac/五态熵概率统计；`soulx_rl/policy.py` 的 `rollout(return_stats=True)`/`collect(diagnose=True)`；数据新增 Pool C `outputs_rl/data_pools/semanticvad_zh.jsonl`（2,434 条，λ=0.1）；其余训练配置、checkpoint、配额、seed、eval/save 与 D1 相同。
6. **无快照**：所有非 D2 实验标记“无法核验”（见上）。
7. **resume**：所有 config `resume=None`；state-50/state-100 目录存在但没有任何实验以 `--resume` 启动（日志与配置均无；D2亦为 fresh run）。

## 3. 数据与事件数量表

### 3.1 数据集条数、长度、来源（见 `extended_data_stats.json`、`outputs_rl/data_audit/`）

| 数据集 | 文件 | clips | blocks（160ms） | 总时长 | 单条时长 mean/P50/P90/max | 单条 blocks mean/P50/P90/max | 语言（clip数） |
|---|---|---:|---:|---:|---|---|---|
| train（Pool A/B） | `train_v3_api/train.jsonl` | 437,899 | 15,218,231 | 676.37 h | 5.56/3.84/11.84/29.3 s | 34.75/24/74/183 | zh 434,041 / en 3,858 |
| val（仅评测） | `train_v3_api/val.jsonl` | 2,000 | 45,432 | 2.02 h | 3.63/2.56/8.80/21.9 s | 22.72/16/55/137 | zh 1,102 / en 898 |
| Pool C SemanticVAD-ZH | `outputs_rl/data_pools/semanticvad_zh.jsonl` | 2,434 | 48,629 | 2.16 h | 3.20/3.20/4.00/6.2 s | 19.98/20/25/39 | zh 2,434 |

- manifest `v3_api_ready.jsonl` 439,899 行（train 437,899+val 2,000）；每行字段无 `duration_ms/decision_ms/rl_events/label_sources`（全 0 行出现），也无 speaker/dialogue/recording ID（只有 `source_id`、`source_group_id`、`source_audio`、`source_sha256` 等）。`source_group_id` 每个 clip 唯一（train 437,899、val 2,000），不能作为对话分组。
- train 来源：DuplexConv-second 211,391、DuplexConv-first 183,347、SmoothConv 37,179、multi-stream-en 2,873、multi-stream-zh 1,727、SID-Bench-en 927、SID-Bench-zh 397、Full-Duplex-Bench 58。val 来源：SID-Bench-zh 614、SoulX-Eval-en 511、multi-stream-zh 246、SoulX-Eval-zh 242、Full-Duplex-Bench 163、SID-Bench-en 152、multi-stream-en 72。val 分布高度集中且与 train 不同（来源 tail split，见 3.4）。
- `split` 字段：train.jsonl 与 val.jsonl 的所有行 `split` 都是 `"train"`（val 2,000 行也全是 `"train"`）；**数据按文件区分 train/val，不依赖行内 split 字段**，行内 `split` 字段对 val 不可用。
- `label_completion` 全部 dense（train 437,899/val 2,000）；`training_schema` 全 `soulx-five-masked-v1`；`timeline_version` 全 `semantic-api-grid-v1`；`block_loss_mask` 全部全 1（mask_has_zero=0，长度失配=0）；无 `-100` 标签、无 masked 块。
- 重复/重叠：train 内 audio_sha256 重复行 10,424（unique sha 427,475）；val 内重复 2 行（unique 1,998）；train∩val audio_sha256=6、source_sha256=6、ids=0、source_id=0、source_group_id=0、source_audio=0；train∩Pool C、val∩Pool C sha 均为 0。无 speaker/dialogue 字段 → 无法判断说话人/对话泄漏。

**五态 token（逐 block 监督）**

| 状态 | train tokens（占比） | val tokens（占比） | Pool C tokens（占比） |
|---|---:|---:|---:|
| idle | 4,311,801（28.33%） | 5,847（12.87%） | 13,051（26.84%） |
| nonidle | 9,718,953（63.86%） | 35,723（78.63%） | 33,041（67.95%） |
| complete | 431,213（2.83%） | 989（2.18%） | 1,990（4.09%） |
| incomplete | 270,115（1.77%） | 748（1.65%） | 496（1.02%） |
| backchannel | 486,149（3.19%） | 2,125（4.68%） | 51（0.10%） |

### 3.2 事件数量、范围、区间长度与来源

所有事件均为 **block_proxy**（train 848,676/848,676、val 3,063/3,063、Pool C 2,499/2,499 的 `mode` 都是 `block_proxy`）；`event_times_nonempty` 均为空；无真实起止毫秒时间；无真实助手播放状态字段（0 条数据提供）。

| 场景 | split | 事件数 | 不同 clip 数 | clip内该场景事件数 P50/P90/max | window 长度 mean/P50/P90/max | semantic 长度 mean | pause 长度 mean | short |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Complete | train | 431,213 | 275,417 | 1 / 3 / 20 | 23.54/19/44/175 | 0 | 0 | 383,150 |
| Complete | val | 989 | 790 | 1 / 2 / 5 | 21.81/19/38/114 | 0 | 0 | 984 |
| Incomplete | train | 270,115 | 172,360 | 1 / 3 / 16 | 14.54/11/26/172 | 0 | 3.43 | — |
| Incomplete | val | 748 | 467 | 1 / 3 / 7 | 12.96/10/23/76 | 0 | 2.04 | — |
| Backchannel | train | 146,197 | 120,607 | 1 / 2 / 10 | 3.33/3/5/33 | 3.33 | 0 | — |
| Backchannel | val | 490 | 437 | 1 / 2 / 3 | 4.34/4/7/18 | 4.34 | 0 | — |
| Barge-in | train | 1,151 | 1,151 | 1 / 1 / 1 | 16.23/12/32/93 | 16.23 | 0 | — |
| Barge-in | val | 836 | 836 | 1 / 1 / 1 | 13.51/12/23/80 | 13.51 | 0 | — |

- 每 clip 事件总数（所有场景合计）：train n=437,899，mean 1.938/P50 1/P90 4/max 21，sum=848,676；val n=2,000，mean 1.532/P50 1/P90 3/max 9，sum=3,063。一个 clip 可产生多个同类和不同类事件（例如 train Complete 单 clip 最多 20 个事件，Incomplete 16 个，Backchannel 10 个）。
- 事件来源（train）：Complete 以 DuplexConv-first 196,472 / DuplexConv-second 228,908 为主；Incomplete 126,647/136,494；Backchannel 64,508/73,201；Barge-in 全部来自 multi-stream-en 213、multi-stream-zh 97、SID-Bench-zh 260、SID-Bench-en 581。val 事件来源：Barge-in 为 SID-Bench-zh 433、Full-Duplex-Bench 155、SoulX-Eval-zh 125、SID-Bench-en 101、multi-stream-zh 13、multi-stream-en 9；Complete 以 SID-Bench-zh 468、SoulX-Eval-en 217、multi-stream-zh 167、Full-Duplex-Bench 76 为主。
- 语言（事件数，train/val）：Complete zh430,920 / en293（val zh641 / en348）；Incomplete zh269,705 / en410（val zh650 / en98）；Backchannel zh145,350 / en847（val zh427 / en63）；Barge-in en794 / zh357（val zh571 / en265）。
- Pool C 事件（仅 CE、不用于 RL 事件）：Complete 1,990（short 1,837）/ Incomplete 496 / Backchannel 13 / Barge-in 0（无 screening，不伪造 BI）。

### 3.3 为什么 train 437,899 条只有 1,151 个 BI 事件，而 val 2,000 条有 836 个

- 事件规则：BI 必须先有 `screening.state == "barge-in"`，再取该 clip 的**第一个 nonidle run**；每 clip 最多产生 1 个 BI 事件。
- train：`screening.state=="barge-in"` 的 clip 只有 1,207 / 437,899（0.276%）；其中 1,151 条有 nonidle run（产生 1,151 事件、来自 1,151 个不同 clip），56 条没有 nonidle → 无 BI 事件。来源：SID-Bench-en 586、SID-Bench-zh 267、multi-stream-en 251、multi-stream-zh 103；语言 en 837 / zh 370；blocks mean 27.14/P50 17/P90 67/max 136。
- val：`screening.state=="barge-in"` 的 clip 有 856 / 2,000（42.8%，比 train 高 151 倍密度），其中 836 条产生事件（836 个不同 clip），20 条无 nonidle。来源：SID-Bench-zh 447、Full-Duplex-Bench 155、SoulX-Eval-zh 125、SID-Bench-en 103、multi-stream-zh 16、multi-stream-en 10；语言 zh 588 / en 268；blocks mean 26.25/P50 19/P90 55/max 137。836 个 BI 事件对应 836 个不同 clip；`source_group_id` 每 clip 唯一（836 个）、`source_audio` 在 val barge-in 中也唯一（856 条 screening clip 对应 856 个 source_audio，836 事件为 836 个 clip）→ 对应 836 个独立音频源文件，没有额外的对话/说话人分组标识。
- **Train 与 Val 的 BI 在来源、语言、标注方法上的异同**：两者都用同一 `screening.state=="barge-in"` + 五态标签的 block_proxy 自动提取（无 ms、无人工核对，标注方法相同）；但 **来源和语言差异大**：train BI 事件以英文为主（794/1151=69.0%），且主要来自 SID-Bench-en/multi-stream-en；val BI 事件以中文为主（571/836=68.3%），且 155 条 Full-Duplex-Bench、125 条 SoulX-Eval-zh 等来源在 train BI 中完全不存在。时长分布接近（train screening mean 27.14 blocks vs val 26.25 blocks，P50 17 vs 19）。
- **2,063 条 barge-in 片段 vs 当前事件数**：2,063 = train 1,207 + val 856，是 `screening.state=="barge-in"` 的**片段数**（clip 级），不是事件数；当前 BI 事件数 = 1,151 + 836 = 1,987，因为 56+20=76 个 screening=barge-in 的 clip 内没有 nonidle 块（无法形成 BI 事件），且每 clip 最多 1 个 BI 事件。二者不是简单相减，片段数 2,063 与事件数 1,987 的差 76 全部是“无 nonidle run”。

### 3.4 Val 的切分来源与排序集中问题

【已确认】`train_2ep_gpu67.sh` 的切分代码先读取 `converted.jsonl` 总行数，`train_n = total - 2000`，把前 437,899 行写入 `train.jsonl`、后 2,000 行写入 `val.jsonl`。我做了字节级比对：`val.jsonl` 与 `converted.jsonl` 的最后 2,000 行 **2,000/2,000 完全一致**（`converted lines=439,899`）。因此 val 是 converted 文件尾部切分，**不是随机/分层切分**。
- val 的 id 顺序并非严格递增：2,000 条中 524..1813 位置共 1,290 条的数值 id 低于 554,277（如 `v3_068847`、`v3_485800`），首 524 条与末 187 条为 554,277..555,203 的高 id；只有 1 处相邻逆序。说明 converted.jsonl 的尾部本身不是按 id 排序的单段，排序/打包过程把低 id 片段混入尾部；不管原因如何，**现状是 val 与 train 的来源/语言/场景分布显著不同**（见 3.1/3.3），导致 val barge-in 不能代表 train barge-in 总体；这属于已确认的分布差异，具体对指标差异的贡献未做加权分析。

### 3.5 不符合规则/跳过的样本统计

- 无任何 `extract()` 异常（extract_errors 为空），无 block_loss_mask 长度失配；raw runs 与提取事件数：Complete raw 431,213 = extracted 431,213（train）、989=989（val）；Incomplete 270,115=270,115 / 748=748；Backchannel 146,197=146,197 / 490=490；无因“前面没有 N”跳过的 Complete/Incomplete（0/0）。
- 唯一事件级跳过是 BI：screening barge-in 中无 nonidle 的 56（train）/20（val）条 → 没有 BI 事件。
- 无事件的 clip：train 28,885/437,899=6.60%（有事件 clip 409,014）；状态组合 `nonidle` 单体 21,916、`idle+nonidle` 6,969（无 Complete/Incomplete/Backchannel 可提取 run）。val 389/2,000=19.45%（有事件 clip 1,611）；`idle+nonidle` 291、`nonidle` 98。
- 这些不是“损坏样本”，只是按当前事件规则没有可评分事件；无标签被删除/重标。

### 3.6 标签来源可信与未知

- 【已确认】**所有 train/val 行与 manifest 行都没有 `label_sources` 字段**（`label_presence` 均为 0）。`events.extract` 的 `sources = meta.get("label_sources") or [None]*n` 使 `trusted()` 对所有块返回 True。因此：
  - 无法逐块关联 label source；无法统计“可信/未知来源”块数（无法确定，不是 0 可信）；
  - 所有 Complete/Incomplete/Backchannel/BI anchor/semantic 块的 trusted 检查实际都通过；
  - `idle/nonidle/complete/incomplete/backchannel` 当前均为 dense 监督，`block_loss_mask` 全 1。
- 另：`rl_events`、`decision_ms`、`duration_ms` 字段亦不存在 → 当前事件完全走 block_proxy 分支；ms 分支代码存在但在这批数据上未执行。

### 3.7 四类事件提取规则（`soulx_rl/events.py::extract` 实际代码）

- **Complete（C）**：逐连续 `complete` run；起点 `start` = 上一个 complete run 结束位置之后、当前 anchor 之前第一个 `nonidle` 且 trusted 的块；anchor = 当前 complete 起始块；终点 `stop` = anchor 之后 `j` 起第一个状态属于 `{nonidle, backchannel, complete}` 的块，若没有则到 clip 末尾；`window=range(start,stop)`；block_proxy 下 `short=(stop-anchor <= 5)`；如果存在 rl_events 的 ms 分支：`short = end < gold+800`，并要求 window 内存在 `gold-150..gold+600` 的 time，short 且无 anchor 则跳过。
- **Incomplete（I）**：逐连续 `incomplete` run；要求 anchor>0 且前一块是 `nonidle`；start 向前延伸整个连续 nonidle 段；j 向后吞并连续的 `incomplete/idle`；要求 j==n 或 status[j]==nonidle，否则跳过；`window=range(start,stop)`、`pause=range(anchor,j)`、anchor=incomplete起始块；特殊分支：若 `screening.state=="incomplete"` 且 clip 无 complete 且 a 是第一个 incomplete，则 window 为从第一个 nonidle 到 clip 末尾。`semantic=()`。ms 分支可提供 pause_ms/resume_ms 定义 pause。
- **Backchannel（BC）**：逐连续 `backchannel` run；全部块 trusted 才产生事件；`window=semantic=run blocks`，anchor=run 起始块；每 clip 可有多个 BC run→多个事件。
- **Barge-in（BI）**：仅当 `screening.state=="barge-in"`；取 `runs(nonidle)` 的第一个 run；anchor/start=run 起始块；`window=semantic=run blocks`；`break` 仅取一个；没有 nonidle 就无事件；ms 分支还要求 gold+50ms 后有可判定 time，并用 gold_blocks 可选独立语义块。
- 评分区间是否包含不属于事件的块：**会**。Complete 的 window 包含 anchor 前的 nonidle 前缀和 anchor 后到 stop 前的 trailing idle/backchannel 块；Incomplete window 包含前导 nonidle + incomplete/pause + 后续 idle；Backchannel 的 window/semantic 是 BC run 本身；BI 的 window/semantic 是 nonidle run。事件语义定义依赖完整 gold 序列（包括 future），但 **RL rollout 输入不泄漏 gold**：`policy.rollout` 只读取 `ids[2+3b:4+3b]` 的音频 token，历史状态用模型自己预测的 token 闭环回灌；`replay` 会把 `seq[4::3]` 覆盖为采样动作；真实标签只用于离线提取/奖励与 CE teacher forcing（CE 的有意监督），不是 rollout 输入。
- ms 分支（当前数据未触发）：有 `rl_events` 时使用 `duration_ms` 与 `decision_ms`（或 `block_availability_ms`）把 start/gold/end 映射为 window；C/B I ms 用真实时间算 delta/L；BC/BI 用 gold_blocks 或时间>=gold 的窗口。当前 `times` 全空，`mode` 全 block_proxy，delta 使用 `160*(p-anchor)`。

### 3.8 真实事件样例（完整 JSON 见 `event_examples.json`）

| 场景 | clip ID / 来源 / 语言 | event | anchor | window | semantic | pause | short / mode | 提取依据 |
|---|---|---|---:|---|---|---|---|---|---|
| Complete | `v3_554376` / multi-stream-zh / zh | 0 | 39 | 1..39（prefix N 从 block1 到 38 + complete block39） | 空 | 空 | True / block_proxy | anchor 39 为 complete run 起点；stop=40=n；stop−anchor=1≤5 |
| Complete | `v3_554378` / multi-stream-zh / zh | 0 | 8 | 1..10 | 空 | 空 | True / block_proxy | gold `0111111120`：anchor=8 complete，前导 N 1..7，stop=10（下一状态 idle 之后结束）→ stop−anchor=2 |
| Incomplete | `v3_554283` / multi-stream-en / en | 0 | 5 | 0..6 | 空 | 5..6 | False / block_proxy | gold `1111130`：anchor=5 incomplete，前导 N 0..4，pause=5..6，j=7=n |
| Incomplete | `v3_554376` / multi-stream-zh / zh | 1 | 8 | 1..8 | 空 | 8..8 | False / block_proxy | gold `…13…`：anchor=8 incomplete run 长度1，前导 N 1..7，j=9 为 N 结束 |
| Backchannel | `v3_554281` / multi-stream-en / en | 0 | 1 | 1..5 | 1..5 | 空 | False / block_proxy | gold `0` + `44444`：BC run 1..5，trusted，window=semantic=run |
| Barge-in | `v3_554285` / multi-stream-en / en | 0 | 1 | 1..11 | 1..11 | 空 | False / block_proxy | screening=barge-in；gold `0`+`1`×11，第一个 nonidle run 1..11 |

（全部样例的完整 gold 状态串、screening_state、stop 等见 `event_examples.json`；未输出完整音频编码序列。）

## 4. 四场景 Reward 和 Loss 实际实现说明

### 4.1 Reward `soulx_rl/reward.py::score` 的实际分支与数值

`reward = E + semantic_weight*S + time_weight*L`；`positions`（参与 policy/KL 损失的动作位置）如下。block_proxy 无 `times`，`delta=160*(p-anchor)`；有 ms 时 `delta = e.times[p]-gold_ms`。

| 场景 | E（事件分） | S（语义分） | L（时间分） | mask / positions | 启用（J0/J1/J3/C1/D1） |
|---|---|---|---|---|---|
| Complete | short: early(p 存在且 delta<−150) E=−2，否则 outcome=short E=0；normal: p 无→missing E=−2；delta<−150→early E=−3；delta≤600→timely E=+1；600<delta≤800→aux E=0；>800→late E=−1 | 仅 short 非 early 时计算：anchor 动作 C→1；N→−0.3；其他→−0.5；normal/early/missing 无 S→0 | 仅 timely 时：delta<0→0.5；否则按 bisect thresholds (160,320,480) 取 (1,0.8,0.5,0.2)；其他情况 0 | 初始 {b∈window \| p为None 或 b≤p}；short 非 early 再 add anchor；else 无额外 | J0: w_S=0,w_T=0；J1/J3/C1/D1: 1/1 |
| Incomplete | p 无→safe E=+1；p∈pause→pause E=−3；否则 speech E=−2 | anchor 动作 I→+0.5；BC→−0.3；否则 0（a>=0 时） | 恒 0 | 初始 {b∈window \| p为None 或 b≤p}；再 add anchor | J0 0/0；其余1/1 |
| Backchannel | window 内任一动作==nonidle→interrupt E=−3；否则 safe E=+1 | 在 semantic 上：q=BC比例，u=nonidle比例，c=是否出现complete；S=q−0.5u−2c | 恒 0 | mask = window ∪ semantic | J0 0/0；其余1/1 |
| Barge-in | p 为 window 内首个 nonidle；ms 时要求 delta≥50 才算 hit；hit E=+1，miss E=−3 | S=−(semantic 中动作==backchannel比例) | 仅 hit 且 ms 时：按 delta bs (120,160,200,320,400) 取 (1,0.8,0.6,0.3,0,−0.5)，否则 0 | mask = semantic | J0 0/0；其余1/1 |

- J0 只用 E（semantic=0,time=0）；J1/J3/C1/D1 全部 E+S+L；J0 的 short 非 early reward 恒为 0，裸 L=0、S 被乘掉。
- 真实 ms 与 block_proxy **不共用同一 L 细节**：BI/BC/L 的差值阈值与 Complete 的 time thresholds 独立；block_proxy 下 L 永远为 0（BI `if success and e.times` 不成立）。当前数据无 ms，所以所有真实训练使用的 L 都是 0。

### 4.2 手算与实际代码核对（完整 30 例见 `reward_examples.json`）

| 例 | actions | E | S | L | reward(w=1) | outcome | positions |
|---|---|---:|---:|---:|---:|---|---|
| Complete short，anchor 选 C（非 early） | [0,1,2,0] | 0 | 1 | 0 | 1.0 | short | [1,2] |
| Complete short，early p=1(delta=−160) | [0,2,2,0] | −2 | 0 | 0 | −2.0 | early | [1] |
| 同上 J0 weights=(0,0) | [0,1,2,0] | 0 | 1 | 0 | **0.0** | short | [1,2] |
| Complete normal timely p=2(delta=0) | [0,0,2,0,0] | 1 | 0 | 1 | 2.0 | timely | [1,2] |
| Complete normal early p=1(delta=−160) | [0,2,2,0,0] | −3 | 0 | 0 | −3.0 | early | [1] |
| Complete normal missing | [0]*5 | −2 | 0 | 0 | −2.0 | missing | [1,2,3,4] |
| Incomplete safe，anchor=I | [3,1,0,0] | 1 | 0.5 | 0 | 1.5 | safe | [0,1,2,3] |
| Incomplete pause 抢话 p=1 | [3,2,0,0] | −3 | 0.5 | 0 | −2.5 | pause | [0,1] |
| Incomplete 恢复后 speech p=3 | [3,1,1,2] | −2 | 0.5 | 0 | −1.5 | speech | [0,1,2,3] |
| BC BC/BC/BC | [4,4,4] | 1 | 1.0 | 0 | 2.0 | safe | [0,1,2] |
| BC N/BC/BC | [1,4,4] | −3 | 0.5 | 0 | −2.5 | interrupt | [0,1,2] |
| BC ID/ID/ID | [0,0,0] | 1 | 0 | 0 | 1.0 | safe | [0,1,2] |
| BI block_proxy N/N | [1,1] | 1 | 0 | 0 | 1.0 | hit | [0,1] |
| BI block_proxy BC/N | [4,1] | 1 | −0.5 | 0 | 0.5 | hit | [0,1] |
| BI block_proxy BC/BC | [4,4] | −3 | −1.0 | 0 | −4.0 | miss | [0,1] |
| BI ms N/N（times=(100,500),gold=50→delta=50） | [1,1] | 1 | 0 | 1 | 2.0 | hit | [0,1] |
| BI ms BC/N（delta=450） | [4,1] | 1 | −0.5 | −0.5 | 0.0 | hit | [0,1] |
| BI ms BC/BC | [4,4] | −3 | −1.0 | 0 | −4.0 | miss | [0,1] |
| BI ms N/N（delta=20<50） | [1,1] | −3 | 0 | 0 | −3.0 | miss | [0,1] |

以上均由当前 `soulx_rl.reward.score` 实际执行得到，非手写预期；`reward_examples.json` 含完整字段。

### 4.3 策略梯度动作位置与归因

1. 同一轨迹的所有 mask 位置共享同一 group advantage：`grpo_loss` 中 `unclipped=ratio*t["adv"]`、`clipped=...*t["adv"]`，一个标量作用于整个 `mask`；因此 BC 轨迹 `N/BC/BC` 若得到负 advantage，后两块正确 BC 动作也一起接受同向负 advantage（虽然 reward 的 S 给了正 recognition 0.5，但梯度是同一 adv）。
2. 每个场景的 mask 规则见 4.1：BC = window∪semantic；BI = semantic（nonidle run）；Complete/Incomplete = window 到首次 target p（p 存在）或整个 window（p 缺失），另加 short anchor / incomplete anchor。**重要**：BC 的 mask 包含 `window` 与 `semantic`，在 block_proxy 中两者都等于整个 BC run；BI 的 mask 只含 `semantic`（非 idle run），不包含历史/前导背景块。
3. BI 轨迹中整条得分低时（miss E=−3、S 负），所有语义位置（包括动作正确的 nonidle/BC）共用同一负 adv；如果轨迹在首个 N 后又出现 BC，所有位置仍受同一个 adv。
4. 每条轨迹的 loss 先按该轨迹自己的有效位置数做 `mean()`（`policy = -min(...)[mask].mean()`；KL 同理）；随后所有 active 轨迹各以全局权重 `1/total_active` 汇总（单卡 `world=1`：`objective=value*(world/total)`，`total` 为全局 active 轨迹数）。**不是按 mask 长度加权到全局 token 均值**：长 mask 与短 mask 轨迹在最终目标中的权重相同。
5. 前缀块可能通过 history 间接影响后续预测：rollout 中每个块的状态预测回灌为下一块输入，replay 中 `seq[4::3]` 为采样动作；即使某些前缀不在 mask，仍在 causal attention 输入中影响后续块 logits（梯度通过共享参数与 attention 隐式传播）。不在 mask 的块（前缀、尾部、其它事件块）不直接进入该轨迹 loss，但会因同一模型参数更新而变化。
6. 掩码长度统计（`mask_stats.json`；按实际规则计算，gold-hit 指用真实五态动作作 p 命中，miss 指全 idle 动作使 p=None）：

| 场景 | split | gold-mask 长度 mean/P50/P90/max | miss-mask 长度 mean | window 长度 mean |
|---|---|---:|---:|---:|
| Complete | train | 20.59 / 16 / 41 / 174 | 23.54 | 23.54 |
| Complete | val | 20.66 / 18 / 36 / 114 | 21.81 | 21.81 |
| Incomplete | train | 14.54 / 11 / 26 / 172 | 14.54 | 14.54 |
| Incomplete | val | 12.96 / 10 / 23 / 76 | 12.96 | 12.96 |
| Backchannel | train | 3.325 / 3 / 5 / 33 | 3.325 | 3.325 |
| Backchannel | val | 4.337 / 4 / 7 / 18 | 4.337 | 4.337 |
| Barge-in | train | 16.23 / 12 / 32 / 93 | 16.23 | 16.23 |
| Barge-in | val | 13.51 / 12 / 23 / 80 | 13.51 | 13.51 |

7. 真实/合成轨迹示例（`trajectory_example.json`，用内存 tiny SoulX 模型、非服务器 checkpoint，不改任何 checkpoint）：Backchannel 示例事件 window=semantic=(0,1,2)、group_size=4，实际 `collect` 得 rewards `[-1.0, -0.3333, -1.0, 1.0]`，group mean/std→每条 traj 打印 `actions/old_logp/replay_logp/reward/E/S/L/adv/positions`；old 与 replay logp 差在 tiny 模型为 0；对 tiny 模型做一次内存 SGD 后同一动作 logp 变化约 −0.283；完整字段见 JSON。真实 checkpoint 的 old/replay 误差见 §9。

### 4.4 Old Policy、Reference、KL、CE 细节

- **Rollout 策略何时固定**：每 round 先 `data.sample(seed+rnd, counts)` 取事件，然后 `collect(raw, ...)` 用当前 policy 的 `model.eval()` 采样 group_size=4 轨迹；所有 key 采完并生成 batch 前不做任何参数更新；`old` 在 rollout 每步保存 `logp.gather(action)` 到 CPU，随后一轮内 `update_epochs=2` 两次更新复用同一 batch 与同一 old，不重新采样。
- **Reference**：启动时加载 `ref=load_model(args.model, dtype, ...)`，`ref.eval().requires_grad_(False)` 并放到 device（非 ref_cpu 时 bf16）；训练全程不更新；`grpo_loss` 中 `t["ref"]` 是 `replay(ref, ids, actions, layout, temperature)` 的旧 log 概率（在 collect 时计算并 `.cpu()`）。
- **KL 方向与形式**：`kl = (logs.exp()*(logs-ref)).sum(-1)[mask].mean()`，其中 `logs=log_softmax(current_logits/temperature)`、`ref=log_softmax(ref_logits/temperature)` → **KL(当前策略‖冻结SFT参考)**，不是 ref‖current；在五个类别上精确求和（非采样近似），只在每条轨迹 mask 位置取均值，然后按 active 轨迹全局汇总乘 β。`β=0.02`（K1=0.05、K2=0.10）。
- **零方差组跳过范围**：`collect` 返回 `active = bool(std >= 1e-6)`；`train.py` 只对 `if active:` 轨迹计算 `t["ref"]` 并加入 batch；inactive 组不产生 policy/KL 梯度。reward/E/S/L 统计仍计入（记录里包含 inactive 组轨迹均值；`active` 计数单列）。
- **整轮无有效组与 CE**：`if total:` 包住 `update_epochs` 循环（`total` 是全局 active 轨迹数；`total>0` 时每 epoch 仍做 CE 微步；`total==0` 整轮跳过包括 CE、optimizer.step、updates 不自增）。J0 28 个零有效轮、S-backchannel 2 轮、S-barge-in 6 轮实际触发；D1/D2/J1/J3/C1 等 zero_valid_rounds=0。
- **CE 与 teacher forcing**：`data.supervised(seed)` 读一条真实 clip；`encode` 返回 `ids`（含真实五态 state token）和 dense labels `y`（0..4）；`supervised_loss` 调 `replay(model, ids, y, layout)` 把动作设为真实标签，取 `logits[0, 3::3]` 的 log_softmax 与 y 做 `F.nll_loss`。**不是**模型采样轨迹，是 teacher forcing。归一化：`nll_loss` 默认 mean → 每条 clip 按该 clip 的 block 数平均；D2 再按每步抽到的 Replay clip 与 Pool C clip 各一条的 per-clip CE 以 `(1−λ)/λ` 加权（不是跨数据池全局 token 加权）。当前 `label_completion=dense`、`block_loss_mask` 全 1 → 无 masked 块；`encode` 遇 −100 会报错。
- **D1/J3 CE 样本与配比**：每 update epoch 抽 1 条 Pool B clip（`data.supervised(seed)`），无第二数据集，λ=0 → `ce=ce_replay`；每轮 2 epochs → 2 条（名义上）真实 clip，但若整轮 total=0 则 0 条（这两实验未触发整轮 zero）。D2 每 update epoch 抽 1 条 Pool B +1 条 Pool C，`ce=0.9*ce_replay+0.1*ce_sem`，每轮最多 4 条（2+2）。
- **梯度累积/加权/日志**：
  - `slots = group_size*ceil(sum(counts)/world)`；`steps = slots + int(alpha>0)`；`Accelerator(gradient_accumulation_steps=steps)`。
  - `acc.backward(objective*steps)` 抵消 Accelerate 对 `gradient_accumulation_steps` 的除法（`backward` 内部把 loss 除 steps）。RL 轨迹 objective=`grpo_loss(...)[0]*(world/total if real else 0)`；CE objective=`alpha*ce`（不除 total 轨迹数，每步一条 clip 的平均 CE）。
  - 记录 `policy`、`kl` 是 `grpo_loss` 返回的未加权策略/ KL 分量（`policy` 不含 βKL）；`ce` 是未乘 α 的 CE（D2 是加权混合 CE）；`total_loss=policy+β*kl+α*ce`。D2 `ce_replay`/`ce_sem` 是各自未乘 α 的分项；`ce_replay_grad`/`ce_sem_grad` 是 `torch.autograd.grad(ce_r/ce_s, params, retain_graph=True)` 的**未加权**总参数梯度 L2 范数（不参与反传、不改变梯度；仅 ce2 启用时计算）。
  - 真实梯度尺度对比（state_head，见 §7）：C1/D1 CE mix weighted范数明显大于策略/KL weighted 范数；因此“α=0.1”不意味着 CE 梯度比策略小，具体见 §7/§8。

### 4.5 梯度更新、学习率与正确性核验

- 每轮每种场景抽样事件数= `scene_counts`（如 3/3/3/3）；实际 active 组数由 reward 方差决定。各实验 `valid_groups` 平均/轮见 §9 表（例如 J0 mean 1.48，C1/D0 6.98，D1 6.96，D2 7.03，S-barge-in 1.95；每轮组数 10 或 12）。
- 归一化：全局 active 轨迹数 `total`；单卡下 `total` 即所有 active 轨迹数；`dummy` 使非 active/不足 slots 的 microstep 计算零损失但仍占 accumulate step；只有 `acc.sync_gradients`（最后一个 microstep）时 `opt.step(); opt.zero_grad(); updates+=1`。因此 `updates = 2 × (# rounds with total>0)`（单卡，无中途 resume）。实际观测：J0 144、S-backchannel 36、S-barge-in 28、S-complete/S-incomplete 40、其余 200（D2 200）。
- 多卡/DDP：**当前所有实验 world=1**，无 DDP/DeepSpeed 实测；代码层面 `world` 来自 `WORLD_SIZE`（`launch_rl.sh` 由 NPROC/NNODES 推导）；`world/total` 归一化 + DDP 梯度平均的设计在单卡下与上述等价；多卡重复平均/放大或不同 rank CE 抽样的一致性 **未验证**（无多卡实验）。无 DeepSpeed 配置（`zero_stage=0`）。
- Scheduler/学习率：无独立 scheduler；每 epoch 前根据 `updates` 计算 `lr`；`planned=rounds*update_epochs`，`warm=ceil(warmup_ratio*planned)`；前 warm 步线性上升，之后线性下降至 `planned`。`updates` 只在 optimizer.step 时增加。J0 因 28 轮零有效只走了 144/200 步，末轮 lr=3e-07（不是其余实验的 5.26e-09），即跳轮会“冻结”学习率日程进度。
- 修改总轮数（100→10/20/40）：`planned` 变化→`warm=ceil(.05*planned)` 和衰减步数都变化（100:planned200,warm10；40:planned80,warm4；20:planned40,warm2；10:planned20,warm1）→ 不可直接比较（需固定总 planned 或修改代码；见 §11）。
- Gradient clipping：每 optimizer step 前 `acc.clip_grad_norm_(model.parameters(), max_grad_norm=1.0)`（非 DeepSpeed）；**未记录裁剪前后梯度范数**（返回值未保存；只有 D2 的 CE 分项 `ce_replay_grad/ce_sem_grad`）。D2 日志显示该分项范数随训练增大（见 §8/§10），但非全局梯度范数。
- 参数更新范围：所有参数 `requires_grad_(True)`，optimizer 包含全部 params（2D+ weight decay 0.01，1D 0）；`tests/test_rl` 的 tiny 训练测试验证 `embed_tokens.weight` 与 `state_head.weight` 都改变，且 resume 逐参数一致；本次未重新做真实 checkpoint 权重 diff（避免大加载）。无梯度为 NaN/Inf 的记录：所有 metrics 数值均为有限（专项检查 finite=True）；代码遇非有限 `objective` 会抛 `FloatingPointError`。
- 单卡 vs 多卡小批次比较：**未验证**（无多卡资源/实验；全部 GPU 忙碌）。old logp 重建误差：见 §1.1/§9（CPU 探针 27 个位置；运行日志无此项）。

## 5. 固定样本诊断（B0/J1/C1-D0/D1/S-backchannel/S-barge-in）

完整逐事件结果：`per_event_predictions.jsonl`（3,063 事件，含 id/event/kind/source/language/gold状态串/各模型 outcome/reward/actions 数字串）；汇总 `fixed_sample_summary.json`；代表样例 `representative_samples.json`；概率子集 `probability_diagnostics.json`。

### 5.1 逐事件转移（全量 3,063 事件配对；“good”定义：Complete=timely/aux/short；Incomplete/Backchannel=safe；Barge-in=hit）

| 对比 | 场景 | n | good→good | good→bad | bad→good | bad→bad |
|---|---|---:|---:|---:|---:|---:|
| **B0 → J1** | Complete | 989 | 878 | 3 | 102 | 6 |
| | Incomplete | 748 | 612 | 0 | 127 | 9 |
| | Backchannel | 490 | 112 | 44 | 161 | 173 |
| | Barge-in | 836 | 200 | 609 | 3 | 24 |
| **B0 → C1** | Complete | 989 | 878 | 3 | 92 | 16 |
| | Incomplete | 748 | 612 | 0 | 124 | 12 |
| | Backchannel | 490 | 92 | 64 | 110 | 224 |
| | Barge-in | 836 | 653 | 156 | 19 | 8 |
| **C1 → D1** | Complete | 989 | 962 | 8 | 11 | 8 |
| | Incomplete | 748 | 733 | 3 | 6 | 6 |
| | Backchannel | 490 | 193 | 9 | 62 | 226 |
| | Barge-in | 836 | 448 | 224 | 44 | 120 |
| **C1 → D0** | 全部四场景 | 3,063 | 全部一致（逐字节相同） | 0 | 0 | 0 |

- B0→J1：barge-in 609/809 正确事件转错误（hit→miss）；backchannel B0 正确 156 中 44 转 interrupt，B0 错误 334 中 161 转 safe。
- B0→C1：barge-in 809 中 156 转 miss（653 保持 hit），miss 27 中 19 转 hit（barge-in 96.77→80.38%）；backchannel 334 个 B0 interrupt 中 110 转 safe、64 个 B0 safe 转 interrupt。
- C1→D1：barge-in 672 hit 中 224 转 miss，164 miss 中 44 转 hit（80.38→58.85%）；backchannel 288 interrupt 中 62 转 safe，202 safe 中 9 转 interrupt（58.78→47.96%）；Complete/Incomplete 净改善很小（good→bad 8/3 vs bad→good 11/6）。
- 代表性样例（完整 actions 见 representative_samples.json）：
  - BI `v3_068891`（SID-Bench-zh，zh，anchor 2，semantic 2..19，gold …nonidle run…）：B0 actions `00011111111111111113` → hit(first=3)；J1/D1 actions `00444444444444444440` → miss(first=None，语义内预测 BC)；C1 actions `00044444444444444444` → miss。
  - BC `v3_554503`（multi-stream-zh，zh，semantic 0..3）：B0 `0440`→safe；D1 `0113`→interrupt(first=1)。
  - BC `v3_554502`（multi-stream-zh，zh，semantic 1..4）：B0 `04444`→safe；J1 `11111`→interrupt(first=1)。

### 5.2 失败原因归类（B0 good → RL bad）

- BI：B0→J1 bad 609 条全部“无 nonidle 预测，多数为 backchannel（609/609 含 backchannel 预测，126/609 含 idle）”；B0→C1 bad 156 条同样 156/156 为 backchannel 多数（6 条含 idle）；B0→D1 bad 320 条 320/320 为 backchannel 多数（55 条含 idle）。
- BC：B0→J1 bad 44 条全部在 BC 语义区间预测 nonidle（44/44，多数 nonidle）；B0→C1 bad 64 条全部含 nonidle（62 多数 nonidle，1 多数 backchannel，1 多数 idle）；B0→D1 bad 35 条全部含 nonidle（34 多数 nonidle，1 多数 idle）。
- 即 RL 模型变小：barge-in 上把 nonidle 换成 backchannel；backchannel 上把 backchannel/idle 换成 nonidle；D1 是进一步向 backchannel 塌缩。

### 5.3 五态混淆与贪心动作统计（全量 dev 文件，关键区间=Complete/Incomplete window、Backchannel/Barge-in semantic）

| 模型 | 场景 | key blocks | micro accuracy | macro per-event accuracy | 连续同状态比例 | 预测类别分布（0/1/2/3/4） |
|---|---|---:|---:|---:|---:|---|
| B0 | Complete | 21,566 | 0.9300 | 0.9191 | 0.8729 | 1695/18274/820/402/375 |
| B0 | Incomplete | 9,692 | 0.9091 | 0.8816 | 0.8656 | 911/8013/139/506/123 |
| B0 | Backchannel | 2,125 | 0.1586 | 0.1544 | 0.9083 | 349/1415/3/21/337 |
| B0 | Barge-in | 11,297 | 0.9393 | 0.9292 | 0.9712 | 254/10611/46/36/350 |
| J1 | Backchannel | 2,125 | 0.5525 | 0.5430 | 0.9792 | 29/913/0/9/1174 |
| J1 | Barge-in | 11,297 | 0.2810 | 0.2266 | 0.9796 | 164/3175/0/9/7949 |
| C1 | Backchannel | 2,125 | 0.4169 | 0.4209 | 0.9511 | 29/1175/0/35/886 |
| C1 | Barge-in | 11,297 | 0.7597 | 0.6586 | 0.9581 | 49/8582/7/87/2572 |
| D1 | Complete | 21,566 | 0.6364 | 0.6217 | 0.8851 | 1992/12302/179/646/6447 |
| D1 | Backchannel | 2,125 | 0.4936 | 0.4673 | 0.9303 | 108/938/0/30/1049 |
| D1 | Barge-in | 11,297 | 0.6019 | 0.5677 | 0.9783 | 135/6792/5/60/4305 |
| S-backchannel | Backchannel | 2,125 | 0.9826 | 0.9787 | 0.9786 | 37/0/0/0/2088 |
| S-backchannel | Barge-in | 11,297 | 0.0000 | 0.0000 | 0.9963 | 39/0/0/0/11258 |
| S-barge-in | Backchannel | 2,125 | 0.0000 | 0.0000 | 0.9352 | 107/1993/2/23/0 |
| S-barge-in | Barge-in | 11,297 | 0.9848 | 0.9803 | 0.9825 | 97/11125/44/31/0 |

（0=idle,1=nonidle,2=complete,3=incomplete,4=backchannel；每个模型完整 5×5 混淆矩阵、All block 混淆、Complete anchor/tail 分布、BC/BI 首块/第二块/后续块分布均在 `fixed_sample_summary.json`，未全部展开。）

- B0 与 D1 的 BC/BI 5×5 混淆（gold 行 × pred 列，顺序 idle/nonidle/complete/incomplete/backchannel）：
  - B0 BC（gold 全为 backchannel 行）：`[349,1415,3,21,337]`；B0 BI（gold 全为 nonidle 行）：`[254,10611,46,36,350]`。
  - D1 BC：`[108,938,0,30,1049]`；D1 BI：`[135,6792,5,60,4305]`。
  - C1 BC：`[29,1175,0,35,886]`；C1 BI：`[49,8582,7,87,2572]`；J1 BC：`[29,913,0,9,1174]`；J1 BI：`[164,3175,0,9,7949]`。
- BC/BI 首块/第二块/后续块动作分布（全部 dev 事件）：
  - Barge-in 首块：B0 622/836 nonidle、195 idle、19 backchannel；C1 370/836 nonidle、34 idle、432 backchannel；D1 423/836 nonidle、82 idle、331 backchannel。第二块：B0 779 nonidle；C1 401 nonidle/435 backchannel；D1 482 nonidle/354 backchannel。后续块（n=9,625）：B0 9,210 nonidle/306 backchannel；C1 7,811 nonidle/1,705 backchannel；D1 5,887 nonidle/3,620 backchannel。
  - Backchannel 首块：B0 256 nonidle/181 idle/53 backchannel；C1 260 nonidle/21 idle/208 backchannel；D1 214 nonidle/74 idle/202 backchannel；J1 263 backchannel/215 nonidle/11 idle（n=490）。
- 完整逐事件预测已在 `per_event_predictions.jsonl`；每个事件均保存 gold 状态串与各模型 actions 数字串，可用于后续任意区间/混淆重算。

### 5.4 五态概率与熵（CPU 固定子集：每场景 48 事件，B0/J1/C1/D1，`probability_diagnostics.json`）

方法：按 id 排序固定抽取每场景 48 个 val 事件（Complete 为 5 个 normal+43 short；I/BC/BI 各 48），CPU 上加载四个 checkpoint，贪心闭环前向，记录每个 block 五态概率；**只用于概率统计，不改变参数、不占 GPU**。完整统计含 micro（全部 key blocks 平均）、macro（每事件先平均再跨事件平均）、target prob P10/P50/P90、P(nonidle)−P(backchannel)、熵、前后位置。

| 模型 | Complete anchor P(complete) mean | Complete key prob (idle/nonidle/complete/incomplete/backchannel) | Incomplete key prob | Backchannel key prob | Barge-in key prob | entropy key mean (C/I/BC/BI) |
|---|---:|---|---|---|---|---|
| B0 | 0.4876 | .126/.772/.041/.027/.035 | .109/.771/.021/.051/.049 | .132/.653/.003/.011/.202 | .027/.791/.007/.008/.167 | .122/.149/.324/.121 |
| J1 | 0.0142 | .057/.564/.002/.030/.348 | .050/.628/.0004/.038/.284 | .000/.926/.000/.002/.072 | .002/.965/.000/.002/.032 | .110/.110/.041/.011 |
| C1 | 0.0179 | .035/.775/.001/.070/.119 | .032/.785/.000/.079/.105 | .002/.919/.000/.014/.065 | .000/.964/.000/.021/.015 | .098/.110/.058/.043 |
| D1 | 0.0028 | .067/.095/.0002/.005/.834 | .066/.144/.000/.014/.776 | .003/.183/.000/.012/.801 | .010/.075/.000/.001/.914 | .124/.117/.043/.082 |

- Complete gold anchor 的 P(complete) 与后继块 P(complete)：B0 anchor mean 0.4876（P50 0.5191、P90 0.8951）、anchor 后块 mean 0.0317；J1 0.0142/0.0153；C1 0.0179/0.0032；D1 0.0028/0.0（后继块 n=87、mean=0、max=0）。这与 D1 的 Complete 漏接/几乎不输出 complete 一致。
- BC/BI 关键区的 P(backchannel) 与 P(nonidle) 差异：B0 BC 0.202 vs 0.653、BI 0.167 vs 0.791；J1 BC 0.072 vs 0.926、BI 0.032 vs 0.965；C1 BC 0.065 vs 0.919、BI 0.015 vs 0.964；D1 BC 0.801 vs 0.183、BI 0.914 vs 0.075。P(nonidle)−P(backchannel) 的 median：B0 BC +0.889、BI +1.000；C1 BC +1.000、BI +1.000；D1 BC −0.998、BI −0.990；J1 BC +0.999、BI +1.000。
- 目标状态概率中位数/P10/P90 等完整字段见 `probability_diagnostics.json`；例子：BC target(backchannel) P B0 mean .202/p50 .0002/p90 .9499；C1 mean .065/p50 0/p90 .0005；D1 mean .801/p50 .9989/p90 1.0。BI target(nonidle) P B0 mean .791/p50 .9997/p90 1.0；C1 .964/.9999/1.0；D1 .075/.0036/.0685。
- 注意：这是 **48 事件/场景子集**，不是全量 3,063；S-backchannel/S-barge-in 未做概率重跑（全量动作统计见 5.3）；全量概率需要额外 GPU/CPU 评测（见 §12 限制）。

## 6. Complete short 数据问题

1. **代码判定**：block_proxy 分支 `events.py` 中 Complete 事件 `short = stop - anchor <= 5`（stop 为 anchor 之后首个 `nonidle/backchannel/complete` 的块或 clip 末尾）；ms 分支用 `short = end < gold_ms + 800`。当前数据无 `rl_events` → 全部走 block_proxy。
2. **Train/Val Complete short/normal**：
   - train：short 383,150 / 431,213 = 88.86%，normal 48,063 / 431,213 = 11.14%。
   - val：short 984 / 989 = 99.49%，normal 5 / 989 = 0.51%。
3. **Gold Complete 后剩余块数**（以 anchor 位置之后到 clip 末尾的块数 `n-1-anchor` 计，不等同于 `short` 判定）：

| 类别 | 0 块 | 1 块 | 2 块 | 3–4 块 | ≥5 块 |
|---|---:|---:|---:|---:|---:|
| train short（n=383,150） | 2,275 (0.59%) | 5,588 (1.46%) | 16,455 (4.30%) | 207,023 (54.03%) | 151,809 (39.62%) |
| train normal（n=48,063） | 0 | 0 | 0 | 0 | 48,063 (100%) |
| val short（n=984） | 175 (17.78%) | 358 (36.38%) | 97 (9.86%) | 31 (3.15%) | 323 (32.83%) |
| val normal（n=5） | 0 | 0 | 0 | 0 | 5 (100%) |

（train short 的 `stop-anchor` 分布为: <=2 102,735；3: 43,172；4: 146,694；5: 90,549；normal 全部 >5。可见 short 主要由“anchor 后遇到下一个 N/BC/C 早”决定，不是总尾部短。）
4. **尾部状态（仅标签，不能确定声学）**：
   - train short：anchor 后第一个块为 idle 325,916 / nonidle 45,612 / backchannel 9,347 / END（无尾部）2,275；尾部包含 nonidle 141,963（37.05%）、complete 125,981、incomplete 59,343、idle 377,540、backchannel 41,477。
   - val short：anchor 后第一块 idle 711、nonidle 90、backchannel 8、END 175；尾部包含 idle 766、nonidle 316、complete 198、incomplete 127、backchannel 29；最后一个尾块 idle 609、nonidle 139、complete 44、incomplete 11、backchannel 6、END 175。normal val（5）：尾第一块 idle 5；尾含 idle 5、nonidle 3、complete 1、incomplete 2、backchannel 1。
   - `endpoint_silence_blocks` 全数据都是 1，无法区分真实静音、用户后续语音或截断；convert.log 报告 `truncated_samples:0`（转换时无截断），但这也不等于声学上未截断。**没有回听/人工核对结果** → 真实声学原因【无法判断】。
5. **short 的事件分/语义分**：short 非 early 时 `E=0`，`S = (actions[anchor]==complete ? 1 : actions[anchor]==nonidle ? −0.3 : −0.5)`，`L=0`；short early（`p 存在且 delta<−150`）时 `E=−2, S=0, L=0`，outcome=early；short 的 mask 非 early 时加入 anchor，early 时只保留 window 中 `b<=p` 的块。
6. **J0 semantic=0 时**：short 非 early reward 只取决于 `E=0`（S 即使算 1 也被乘 0，L=0）→ 4 条轨迹若都不 early 则 reward 全 0、std=0、active=False；short early 才是 −2。J0 的 Complete 组因此大量零方差（J0 平均 active 组 1.48/10，整体 28 个零轮；Complete 的 short 占 train 88.86%）。
7. **四条轨迹 reward 相同**：`collect` 中 `std=rewards.std(unbiased=False)` 若 `<1e-6`，主动标记 `active=False`；train 循环不为该组轨迹计算 reference、不加入 batch → 该组无 policy loss、无 KL 项梯度；统计仍记录其 reward/E/S/L 均值；若整轮所有组 inactive，则 `if total:` 跳过整轮（含 CE 与 optimizer.step）。
8. **val normal 仅 5 个**：`timely` 成功率以 5 个 normal 为分母（4/5→2/5 对应 80%→40%），单个事件翻转 20pp，不可作为可靠统计比较；§6.5 也明确提示 n=5 不可靠。建议用固定 600/800ms 的真实时间窗口，但当前无 ms 字段；无法从 block_proxy 生成可靠 ms 窗口（block 只有 160ms 分辨率，且 normal 仅 5 条）。
9. **Easy-Turn 800 与 val 代理指标**：Easy-Turn 编码文件 `/data/s00930307/tmp/easyturn_coded_rounds_tail800.jsonl` 共 800 行，id 形如 `complete_real_001`；与 val 2,000 行 `id` 重叠 0、无 audio_sha 字段可比较（量测 0 个共同 id；val 与 Easy-Turn 的 audio_sha 集合无交集字段）。Easy-Turn 有 300 complete/300 incomplete/100 backchannel/100 wait、真实 speech_end/available_ms；val Complete 代理是 block_proxy 标签派生（984 short+5 normal）。两者不能逐样本关联；J0 的 Easy-Turn 漏接（on_time 106/400、miss 287/400）与 val Complete 代理不能直接一一对应。

## 7. BC/BI 梯度诊断结果及限制

- 方法/命令（CPU，只读，不执行 optimizer.step，不覆盖/不写模型）：`python outputs_rl/system_audit_20261223/audit_grad_diagnostics.py --checkpoint <path> --name <B0|C1|D1> --batches 2 --seeds 2`。
  - checkpoint：B0=`.../checkpoint-1370`；C1=`outputs_rl/C1/final`；D1=`outputs_rl/D1/final`；reference 固定为 checkpoint-1370（用于 KL）。
  - 样本：val 中按 id 排序、长度 4≤stop≤24 的前 8 个 Backchannel 与 8 个 Barge-in 事件，分为 2 个固定 batch（每 batch 4 BC+4 BI）；每个 batch 用 seed 0/1 独立采样 group_size=4 rollout；CE 固定 clip：Replay `v3_000000..v3_000003`（train 前4条），Pool C `zh__mandarin_330__turn_000`、`zh__mandarin_601__turn_000`、`zh__mandarin_1202__turn_000`、`zh__mandarin_2338__turn_000`（前4条）。
  - 梯度仅计算 `state_head.weight`（[5,1024]）；backbone 参数设为 requires_grad=False 以仅诊断分类头（避免全模型反向；非“全参数/backbone层”诊断）；同轨迹 mask 均值，按全局 active 轨迹数归一；`BC policy`/`BI policy` 为 PPO policy 项梯度，KL 为 `0.02×mean KL` 项，CE mix 为 `0.1×[0.9 CE_replay+0.1 CE_sem]`（CE 原始梯度范数：B0 5.06 replay/20.35 sem/mix 6.16；C1 72.61/63.59/71.28；D1 55.10/56.92/54.86；因为 D1 实际是 λ=0，报告同时给出 replay 与 mix 口径）。无 optimizer step 调用。
- 结果（4 个 batch×seed 组合；某 combo 若某场景 active 组=0，梯度标 None，不计入余弦；均值为有效 combo）：

| checkpoint | 有效 combo（总=4） | active BC 组 mean[min,max] | active BI 组 mean[min,max] | BC policy weighted norm mean[min,max] | BI policy weighted norm mean[min,max] | cosine(BC,BI) mean (n, 范围) | cosine(BC,CE mix) mean (n, 范围) | cosine(BI,CE mix) mean (n, 范围) | KL weighted norm mean[min,max] |
|---|---|---:|---:|---:|---:|---|---|---|---:|
| B0 | 4 | 3.75 [3,4] | 1.25 [0,2] | 9.33 [3.63,15.37] | 2.60 [1.57,4.32] | −0.422 (3; [−0.901,−0.069]) | +0.564 (4; [0.403,0.803]) | −0.385 (3; [−0.500,−0.216]) | 0.065 [0.047,0.082] |
| C1 | 3 | 1.25 [0,2] | 0.50 [0,1] | 2.65 [2.30,3.12] | 3.24 [2.00,4.49] | +0.053 (2; [−0.517,+0.623]) | +0.082 (3; [−0.241,+0.332]) | +0.267 (2; [0.262,0.272]) | 0.710 [0.518,0.821] |
| D1 | 4 | 1.25 [0,2] | 1.50 [0,3] | 8.75 [2.81,19.17] | 2.11 [0.71,3.48] | −0.535 (2; [−0.680,−0.390]) | −0.522 (3; [−0.821,−0.337]) | +0.681 (3; [0.488,0.815]) | 0.198 [0.050,0.285] |

- **解释与限制**：
  - 每个 combo 只有 4 个 BC+4 个 BI 事件；active 组常为 0–4，C1 有 1 个 combo 全部零 active（未计），D1 有 combo 仅 BI active；有效余弦数量只有 2–4 个 → 均值/方差很大，**不能**据此断言“整体训练梯度冲突”。例如 C1 的 BC-BI 余弦在 −0.517 与 +0.623 之间变号；D1 的两个有效值方向均为负（−0.68、−0.39），B0 三个值均负（−0.90、−0.30、−0.07）；这是“小样本下方向倾向”而非全局结论。
  - 在 state_head 上，C1/D1 的 CE mix weighted 范数（7.13、5.49）明显大于 policy/KL 的 weighted 范数；B0 的 CE mix weighted 0.616 小于 BC policy 9.33。若只看 `α=0.1` 容易误以为 CE 很弱，实际梯度尺度需按模型/层测；但这里只测 state_head，未测 backbone 最后层/全参数，且 CE 样本只有 4 条 clip。
  - 现有训练日志的梯度诊断只有 D2 的 `ce_replay_grad`/`ce_sem_grad`（每轮一条 clip，raw 未加权）：D2 前10轮均值/后10轮均值/末轮为 replay 10.35/25.05/28.61、sem 12.02/13.76/9.19；这两个值与上述离线 state_head 测试不可直接相加比较（不同模型、checkpoint、样本、层范围、是否含权重）。

## 8. SFT CE 与 KL 的实际作用及范围

- **公式**：`L = L_GRPO( policy + β·KL(当前||冻结SFT) ) + α·CE`；`L_GRPO` 内 `KL` 只在每条轨迹 mask 位置求均值并精确对五类求和；`CE` 为真实标签 teacher-forcing 的五态逐块 `nll_loss`，每条 clip 内按块平均；D2 为 `CE=(1−λ)CE_Replay+λCE_SemVAD-ZH`，α=0.1、λ=0.1。
- **α、β 实际取值及生效范围**：J0 α0 β.02；J1 α0 β.02；J3/J3a/J3b α=0.1/0.3/0.5 β.02；K1 β.05、K2 β.10 α0；C1/D0 α0 β.02；D1 α.1 β.02；D2 α.1 β.02 λ=.1。`β` 只作用于 active 轨迹的 mask 位置 KL；`α` 只作用于每个 update epoch 的 CE 微步（且整轮 total=0 时跳过，见 §4.4）。因此 **α=0.3 在 J3a 的含义是每个 update epoch 1 条随机真实 clip 的 CE 梯度乘以 0.3，与 RL 轨迹梯度共同累积**；不是 30% 样本量，也不是每个场景分别加权。
- **有效性与漂移**：带 CE 的实验 CE 日志（每条 clip 的 per-clip mean NLL，前10→后10/末轮）均在上升而非下降：J3 0.102→0.336（末0.462）、J3a 0.100→0.233（末0.300）、J3b 0.099→0.206（末0.252）、D1 0.102→0.319（末0.375）、D2 0.103→0.265（末0.309；其中 ce_replay 0.100→0.278 末0.337 上升，ce_sem 0.125→0.148 末0.061 下降）。说明当前随机抽 clip 的 CE 日志没有呈现“约束增强”；是否是抽样方差、优化冲突或数据难度变化无法从现有日志单独判定。
- **KL**：无平台：J0 0.011→0.117（末0.335）；J1 0.008→0.277（末0.211）；J3 0.007→0.146（末0.231）；K1 0.009→0.291（末0.371）；K2 0.007→0.197（末0.282）；C1/D0 0.006→0.309（末0.348）；D1 0.006→0.164（末0.221）；D2 0.0044→0.119（末0.157）。KL 升高不单独等于“不收敛”，但同时 active 下降、reward 漂移/退化、dev-50→100 漂移见 §1/§10；没有数学意义上的收敛证明。
- **旧/reference/temperature**：reference 始终为 checkpoint-1370（冻结）；rollout 与 grpo/ref replay 使用相同 args.temperature（所有实验=1.0）；`supervised_loss` 调用 `replay` 使用默认 temperature=1.0，若将来改 temperature≠1 则 CE 与 policy 温度语义不一致（当前无影响）。old logp 在采样时保存，一轮两次 update 共用；本次 CPU 探针误差 3.5e-7/4.4e-6。

## 9. 多卡、梯度累积、概率回放等实现正确性核验

- **单卡/多卡**：所有 config `world=1、zero_stage=0`，无 DeepSpeed/DDP 实验 → 多卡小批次对比 **未验证**。代码层面：`slots=group_size*ceil(sum(counts)/world)`；`steps=slots+int(alpha>0)`；多卡时 `objective` 乘 `world/total`；DDP 默认对梯度取平均，理论上 `(world/total)` 抵消；不同 rank 的事件划分按 `keys[process_index::world]`；真实多卡一致性未测。
- **梯度累积缩放**：`Accelerator(gradient_accumulation_steps=steps)`；`acc.backward(objective*steps)` 与 `Accelerator.backward` 内部 `loss/gradient_accumulation_steps` 相消；单卡实测 updates=预期；没有重复除以/放大 steps 的日志证据，但通过代码与 D0 逐字节复现间接验证。
- **Optimizer/scheduler 次数**：无 scheduler 对象，只在 `if acc.sync_gradients` 时 `opt.step(); opt.zero_grad(); updates+=1`；lr 在每个 epoch 开头按 updates 设定。若 total=0 整轮跳过 → optimizer 与 lr 日程都不前进（J0 观察到末 lr 3e-07 vs 其他 5.26e-09）。
- **模型参数更新**：全部参数（embedding/backbone/state_head）requires_grad；`tests/test_rl` 的 tiny 训练断言 embedding 与 state_head 权重均改变；本次未对真实 checkpoint 做全参数 diff（避免大加载/写文件），但代码与配置一致。
- **梯度裁剪/非有限值**：每步 `acc.clip_grad_norm_(...,1.0)` 但**未记录裁剪前后全局梯度范数**；代码 `if not torch.isfinite(objective): raise FloatingPointError`；所有检查的 metrics 数值有限（finite=True），未见 NaN/Inf记录；D2 只有 CE 分项原始梯度范数日志。
- **概率回放/闭环**：
  - `rollout` 每条轨迹 `cache=None` 重新开始，逐块输入 2 音频 token + 回灌状态；`history=inputs[:2]` 起头；`collect` 对同事件每条轨迹独立调用 rollout，缓存互不共享；`evaluation` greedy rollout 同样独立。
  - `replay` 取整段 `ids[:2+3*len(actions)]`，覆盖 `seq[4::3]` 为 `states[a]`，模型 `use_cache=False` 一次前向取 `logits[0,3::3]`；与 rollout 的 old logp 在 checkpoint-1370 CPU 探针（4 BC 事件、27 位）差 mean 3.48e-7、max 4.41e-6；temperature 在 rollout/replay/ref 中一致（1.0）。
  - `load_model` 强制 `model.config.soulx_history={}`（RL 不启用 SFT 的随机 BC 历史扰动）；checkpoint config `soulx_history=None`；`encode_sequence` 的 `bc_boundary_extend` 默认 False，RL `data.encode` 未传该参数；因此 RL 没有随机改写 BC 前缀或延展边界。
  - `soulx_swift` SFT `state_loss` 与 RL CE 都使用 `replay`/labels unshifted + causal 一次 shift；SFT 支持 `-100` mask（当前数据无），RL encode 拒绝 -100；SFT 默认 `soulx_loss` 与普通 CE 等价的代码分支已核对（focal=0/class_weights=1/confusion=0/transition=1）。

## 10. 已有真实系统评测结果

### 10.1 当前 val 模型级贪心闭环（3,063 事件，block_proxy，无后处理）

| 模型 | complete/short early | complete/normal timely(/5) | incomplete interrupt | backchannel interrupt / recognition / idle | barge-in success | 数据/口径 |
|---|---:|---:|---:|---|---:|---|
| B0 (checkpoint-1370) | 107/984=10.87% | 4/5 | 136/748=18.18% | 334/490=68.16% / 0.154 / 0.2093 | 809/836=96.77% | val 3,063，`baseline.jsonl` |
| J0 final | 0/984=0% | 1/5 | 0/748=0% | 222/490=45.31% / .386 / .1667 | 350/836=41.87% | `dev-100.jsonl` |
| J1 final | 5/984=0.51% | 1/5 | 9/748=1.20% | 217/490=44.29% / .543 / .0155 | 203/836=24.28% | `dev-100.jsonl` |
| C1 final / D0 final | 16/984=1.63% | 2/5 | 12/748=1.60% | 288/490=58.78% / .421 / .0156 | 672/836=80.38% | `dev-100.jsonl`（D0 字节同 C1） |
| D1 final | 13/984=1.32% | 2/5 | 9/748=1.20% | 235/490=47.96% / .467 / .0642 | 492/836=58.85% | `dev-100.jsonl` |
| D2 final | 19/984=1.93% | 3/5 | 18/748=2.41% | 258/490=52.65% / .414 / .0753 | 599/836=71.65% | `dev-100.jsonl`（12:09 完成） |
| S-backchannel / S-barge-in | 0% / 10.77% | 0/5 / 4/5 | 0.13% / 18.58% | 0% .979 / 97.55% .0 | 0% / 100% | `dev-20.jsonl` |

（其余 J3/J3a/J3b/K1/K2/S-complete/S-incomplete 见 §1 总表与 `experiment_summary.json`。）

### 10.2 Easy-Turn 800（模型级+固定后处理 confirmed 决策）

数据 `/data/s00930307/tmp/easyturn_coded_rounds_tail800.jsonl`，800 行，`label_counts=complete 300 / incomplete 300 / backchannel 100 / wait 100`；id 为 `complete_real_001` 等，和 val 2,000 id 零重叠。`eval_easyturn` 配置：`event_time=confirmed`，`window_ms=[-150,800]`，`speaking_source=vad`，`cancel_feedback=incomplete`，bias=1.5，hold_ms∈{0,240,400}，scorer=first_confirmed_candidate，draws=2000，seed=42。n=400 是 positive 分母（complete+wait）或 negative 分母（incomplete+backchannel），不是 800。

| 模型 | 配置 | on_time | early | miss | false_interrupt |
|---|---|---:|---:|---:|---:|
| checkpoint-1370 (B0) | b1.5_h0 | 274/400=68.5% | 124/400=31.0% | 2/400=0.5% | 274/400=68.5% |
| checkpoint-1370 (B0) | b1.5_h240 | 355/400=88.75% | 42/400=10.5% | 3/400=0.75% | 255/400=63.75% |
| checkpoint-1370 (B0) | b1.5_h400 | 373/400=93.25% | 23/400=5.75% | 4/400=1.0% | 246/400=61.5% |
| J0 final | b1.5_h0 | 106/400=26.5% | 7/400=1.75% | 287/400=71.75% | 8/400=2.0% |
| J0 final | b1.5_h240 | 108/400=27.0% | 1/400=0.25% | 291/400=72.75% | 8/400=2.0% |
| J0 final | b1.5_h400 | 106/400=26.5% | 1/400=0.25% | 293/400=73.25% | 7/400=1.75% |

- 旧基线 `evals_api/easy_base`（main_prep_state）与 `checkpoint-959` 也有 Easy-Turn 结果，但不是本次 RL 实验，不列入决策表。J0 的 miss_breakdown：`b1.5_h0` late=0/no_event=287；`h240` 0/291；`h400` late=2/no_event=291。
- Easy-Turn 无 barge-in 类别；不能给 barge-in success/检测时延/系统停声时延；false_interrupt 是 incomplete+backchannel 合计，无分场景 recognition/抢话细分口径（即“无数据”）。真实系统停声时延、assistant 播放/停声记录：**无数据**。
- 其余模型 J1/C1/D1/D2 的 Easy-Turn 模型级/后处理/真实 BC-BI/系统级评测：**未找到结果文件，无数据**。
- 旧 `evals_api/val_ckpt1370.json`（2000 samples，closed_loop_continuous_context，block-level）显示 closed_loop_accuracy 0.89595、teacher_forced_accuracy 0.95195（base 0.5075/0.8531）；它是早期 block-level 评测，不是当前 event-level 贪心闭环指标，不能与上表混用。
- 结论：只有 B0 和 J0 有 Easy-Turn 两种口径结果；仅 J0 有完整后处理 confirmed 结果；没有任何带真实 BC/BI 毫秒边界或系统播放/停声记录的结果。**不可把 block_proxy BI success 当作真实 BI 成功率，也不可把模型决策时延与系统停声时延混为一项（两者均无数据）。**

## 11. “小数据、少更新、单场景 + 混合 CE”可行性信息与最小改动清单

1. **固定训练事件子集 / 独立验证事件子集**：当前不支持在 clip 内按事件过滤（`Dataset` 扫描整个 JSONL，按 event pool 建索引，无 allowlist）；可通过外部构造只含选定 clip 的 JSONL + manifest 作为 `--data/--val` 使用现有代码（但 clip 内所有事件都会被提取）；要固定“事件 ID 列表”需改 `soulx_rl/data.py::Dataset.__init__/parse`（过滤 event j）与 `soulx_rl/train.py` 的 `--data/--val` 事件过滤；验证集 `evaluation.evaluate` 遍历 `data.pool.values()` 全部事件，也需要在 Dataset 层面过滤或构建独立 eval subset 文件。
2. **BC-E / BC-ES / BI-E / BI-ES 四组**：当前只能整体开关 `semantic_weight` 和 `time_weight`，不能分别开关 S 内的多个分量：
   - BC-E 可用 `EXP=S-BC` + `semantic_weight=0` 近似得到“仅事件奖励 E”（当前 `reward.score` BC 的 S 置零；但会同时把其他场景 S 清零，单场景可；joint 不行）。
   - BI-E 可用 `EXP=S-BI` + `semantic_weight=0,time_weight=0` 得到仅 E（block_proxy 下 L 本来=0）。
   - BI-ES = BI 的 E + S（S 当前正是 `−sum(BC)/len(semantic)`，即误认 BC 惩罚）→ 可用 `semantic_weight=1` 得到，但 joint 下会影响其他场景。
   - **BC-ES 不能直接得到“E+仅 BC 识别比例 q”**：当前 BC 的 S=`q−0.5u−2c` 三个分量绑定；若要求 BC-ES=E+q（不惩罚/不作弊），需要改 `soulx_rl/reward.py::score` 把 q、u、c 的系数做成参数（或新增 `bc_recognition_weight` 等）；当前没有独立配置项。BI 的 `S` 只有 BC 比例惩罚，若要保持 BI-E/BI-ES 可独立也建议参数化。
3. **修改函数/配置（精确）**：`reward.score(e, actions, semantic_weight=1., time_weight=1.)` 增加分量权重（如 `bc_recog_weight`, `bc_nonidle_weight`, `bc_takeover_weight`, `bi_bc_weight`, 或 `cs_weights`）；`train.py::arguments()` 增加对应参数并做非负校验；`run()` 把 weights 传入 `policy.collect`（`collect` 目前签名 `(model, ids, event, layout, weights, size, temperature, diagnose)` → `score(event, actions, *weights)` 需同步扩展）；`soulx_rl/loss.py` 不需变只要 loss 输入正确；配置文件/resume contract 自动记录。
4. **单场景 RL + 混合 CE**：当前支持 `--sft-alpha >0` 且 `--ce-data2 <poolC>` 与 `λ` 混合，CE 来自主 `data`（Pool B `train.jsonl`）与 ce2（任意可 `encode` 的 JSONL）。但主 Data 只有一个 Pool B 数据集，不能按“四场景+背景”权重自动分层抽 CE；可在不改代码情况下预先构建一个按所需比例重复/合并 clip 的 JSONL 作为 `--ce-data2` 并将 `ce_lambda=1.0`（仅两池混合；且重复 clip 会改变有效样本量）；要按场景 clip 配额/权重抽样并无代码改动支持；需改 `train.py` 增加 CE 采样器/多池配置。
5. **分别记录 CE 中各场景剪辑数与实际参与 CE 的五态块数**：当前 `metrics.jsonl` 只有 `ce_replay`,`ce_sem` loss 和 D2 的新增梯度范数，没有 CE clip 的场景来源计数或五态块计数；`Dataset.supervised` 只返回 `(ids,y)`，不带元数据/场景；需改 `data.py::Dataset.supervised`（返回 id/meta/state counts 或新增方法）+ `train.py` 累加日志。
6. **按 optimizer step 10/20/40/80 保存和评测**：当前 `save_every/eval_every` 是 round 单位（`if rnd%eval_every==0` / `if rnd%save_every==0` in `train.py::run` 循环）；无法按实际 optimizer step。需改 `train.py` 在 `if acc.sync_gradients: updates+=1` 处按 updates 触发 eval/save（或增加 `--eval-step/--save-step`），且 evaluation 需要当前模型且不写覆盖旧路径（新增 `dev-step-*.jsonl`）。不改代码时只能近似 `rounds→steps`（2步/轮，但 zero round 会跳步，不精确）。
7. **短实验学习率日程**：见 §4.5；`planned=rounds*update_epochs` 随 rounds 变化（10/20/40轮改变 warmup/衰减总步数）；要跨实验可比需加 `--lr-horizon`（固定 `planned`）或固定 warmup/decay 公式；当前无该选项。
8. **同一套验证事件输出概率/混淆/逐事件预测**：当前 `evaluation.evaluate` 写 `dev-*.jsonl`（每事件 actions/outcome/reward/anchor/window/gold_ms，但**无逐块概率/熵/混淆矩阵**）；`policy.rollout(..., return_stats=True)` 已能返回五态概率/熵但 `evaluate` 未使用。需在 `evaluate` 增加保存 probabilities/entropy 或单独诊断脚本；现有 per-event 预测/混淆可离线重算（本报告已完成动作级）。
9. **最多能构建多少互不重叠的高可信 BC/BI/Complete/Incomplete 训练/验证事件**：
   - 计数上限（不同 clip 数 = 可建“每 clip 取一事件”的非重叠集合上限）：train Complete 275,417、Incomplete 172,360、Backchannel 120,607、Barge-in 1,151；val Complete 790、Incomplete 467、Backchannel 437、Barge-in 836；Pool C 1,963/486/11/0。
   - “高可信”当前无法认证：无 `label_sources`（全 trusted）、无 ms 边界、无人工核对；只能称“自动 block_proxy 事件”。若要 clip 内多事件互不重叠，需按区间做区间调度（当前未计算）；若要求同一 clip 不重复使用，则上述不同 clip 数为上限。跨 split 需先剔除 6 条 train∩val sha 重叠 clip（可能还有 val 尾部异常来源）。
10. **BI/BC 各 200 训练 +100 独立验证是否可行**：数量上可行（BI train 1,151 事件/1,151 clip，val 836/836；BC train 146,197/120,607，val 490/437）。独立验证可保证 clip/source_audio/sha 不重叠（train∩val source_audio=0，sha 6 需过滤）；但 BI 的 train/val 来源与语言显著不同（train 英文为主、val 中文为主），随机抽 val 100 条不能代表 train BI 总体；且没有 speaker/dialogue ID 做分组，只有 `source_audio`（每 clip 唯一）可保证 clip/源文件级隔离，不能保证对话/说话人级。
11. **按录音/对话/说话人分组**：manifest 无 speaker_id/dialogue_id/recording_id 字段；`source_group_id` 每 clip 唯一（不能对话分组），`source_audio` 路径可作源文件/录音分组（train 内 source_audio 无共享、train∩val=0），`audio_sha256` 可检测重复；需改数据侧增加字段或从 raw path 解析，当前无法按对话/说话人防泄漏。
12. **可靠 600/800ms 完整 Complete 验证窗口**：当前无 `rl_events`/`decision_ms`/`duration_ms`，无法提取真实毫秒边界；block_proxy 只有 160ms 块，600ms=3.75块/800ms=5块只能近似，且 val normal Complete 仅 5 个 → **无法可靠构建**。需要上游补充 ms 标注（或回听重建）。
13. **CE 系数 0.3、KL 0.02 含义及生效范围**：α=0.3 是每次 update epoch 的单条/混合真实 CE loss 的乘数（J3a；不是样本比例）；β=0.02 是每条 active 轨迹 mask 位置 KL(当前||冻结参考) 的乘数；只在 active（零方差跳过）轨迹/有 total>0 的轮次生效；总 loss 日志 `total_loss=policy+β*kl+α*ce`；CE 是 per-clip per-block mean；KL 是 exact 5-class sum。
14. **整批零方差时 CE 是否跳过**：是，见 §4.4；当前 `if total:` 包住 CE；若目标是“始终保留 CE”，需把 CE 微步从 `if total:` 内移出/在 total==0 时单独做 CE optimizer step（并决定是否更新 lr/updates 计数）；否则零方差轮次（J0 28 轮等）完全无 CE 更新。
15. **最小代码改动/测试清单（未执行）**：
   - `soulx_rl/data.py`：`Dataset.__init__/parse` 加 event allowlist 或 subset manifest；`supervised` 返回来源/状态计数（CE 统计）；新增 subset 构建脚本（按 clip/sha/source_audio 去重、train/val 隔离）。
   - `soulx_rl/reward.py`：`score` 拆分 BC/BI 的 S 分量权重；保持现有默认值完全等价。
   - `soulx_rl/train.py`：新增 reward mode/CE pool 参数；`if total:` 外移 CE 保持路径；step-based eval/save；`--lr-horizon`/固定 LR 日程；日志 CE 场景/块计数。
   - `soulx_rl/evaluation.py`：落盘概率/熵/混淆/逐事件；复用 `rollout(return_stats=True)`。
   - 测试清单：扩展 `tests/test_rl/test_soulx_rl.py`（BC-E/BC-ES/BI-E/BI-ES 的精确数值、default 等价旧 score、零方差 CE 仍执行的测试、step-based save/eval 测试、subset 过滤/无泄漏测试、概率/混淆输出 shape 和和=1）；跑 `pytest tests/test_rl -q` 及小规模单卡 smoke；不覆盖原实验目录。

## 12. 附录

### 12.1 结构化结果与诊断文件（全部在 `outputs_rl/system_audit_20261223/`）

| 文件 | 内容 |
|---|---|
| `AUDIT_REPORT.md` | 本报告 |
| `structured_findings.json` | 顶部汇总（环境、D2、数据、关键指标、文件清单） |
| `audit_manifest.json` | 所有诊断输出文件路径 + sha256 |
| `experiment_configs.json` / `experiment_summary.json` | 16 实验 config/最终 dev/metrics 汇总 |
| `extended_data_stats.json` | 扩展数据统计（事件/尾部/BI/重叠/标签字段/来源） |
| `mask_stats.json` | 训练/验证各场景 mask 长度分布 |
| `reward_examples.json` | 30 个真实 `score()` 手算核对例子（E/S/L/reward/positions） |
| `trajectory_example.json` | tiny 模型真实轨迹 old logp/adv/mask/更新前后 logp 示例 |
| `model_input_example.json` | 真实 val 剪辑（v3_554502）前两块输入/标签/logits/概率 |
| `old_replay_logp_probe.json` | checkpoint-1370 CPU old vs replay logp 误差 |
| `fixed_sample_summary.json` | 配对转移/全量混淆/位置分布/原因分类/重复率 |
| `per_event_predictions.jsonl` | 3,063 事件逐事件 gold/各模型 outcome/reward/actions 数字串 |
| `representative_samples.json` | B0→J1/C1/D1 失败代表样例（ID/actions/区间） |
| `probability_diagnostics.json` | B0/J1/C1/D1 固定子集（48/场景）五态概率/熵/target prob/位置统计 |
| `grad_diagnostics_B0.json` / `grad_diagnostics_C1.json` / `grad_diagnostics_D1.json` | state_head 离线梯度范数/余弦/active 组/CE clip 列表 |
| `D2_dev50_summary.json` / `D2_dev100_summary.json` | D2 两个 dev 汇总 |
| `event_examples.json` | 4 场景真实事件提取样例 |
| `audit_data_extended.py` / `audit_mask_stats.py` / `audit_reward_examples.py` / `audit_cpu_probe.py` / `audit_probability_diagnostics.py` / `audit_grad_diagnostics.py` | 本次只读诊断脚本（可直接重跑） |

### 12.2 执行命令（本次新增诊断均 CPU 只读、未改参数）

```bash
cd /data/s00930307/2012_training/rl-training-20261222
export PATH=/data/s00930307/conda_envs/vllm_qwen_92/bin:$PATH
python outputs_rl/system_audit_20261223/audit_data_extended.py          # 60s, read-only scan of train/val/manifest
python outputs_rl/system_audit_20261223/audit_mask_stats.py             # 52s, read-only scan
python outputs_rl/system_audit_20261223/audit_reward_examples.py        # actual reward.py score() + tiny model
python outputs_rl/system_audit_20261223/audit_cpu_probe.py              # CPU forward on checkpoint-1370 only; no writes to model
python outputs_rl/system_audit_20261223/audit_probability_diagnostics.py # CPU, 4 checkpoints, 4×48 events; no parameter change
python outputs_rl/system_audit_20261223/audit_grad_diagnostics.py --checkpoint outputs_rl/C1/final --name C1 --batches 2 --seeds 2
python outputs_rl/system_audit_20261223/audit_grad_diagnostics.py --checkpoint outputs_rl/D1/final --name D1 --batches 2 --seeds 2
python outputs_rl/system_audit_20261223/audit_grad_diagnostics.py --checkpoint /data/s00930307/vad_data_pipline/api_relabel/train_v3_api/out_2ep/checkpoint-1370 --name B0 --batches 2 --seeds 2
python outputs_rl/system_audit_20261223/audit_fixed_samples.py          # reads existing dev-*.jsonl; no model forward
```

- `audit_data_extended.py` / `audit_mask_stats.py` 只读打开 train/val/manifest；`audit_cpu_probe.py` 只在 CPU 前向 checkpoint-1370（不保存/不修改权重）；`audit_probability_diagnostics.py` 与 `audit_grad_diagnostics.py` 在 CPU 加载 checkpoint、只读前向/反向到 `torch.autograd.grad`，**未调用 optimizer.step、未保存任何权重/覆盖 checkpoint**。全部 GPU 未使用，与 D2 无干扰。
- 已有 Easy-Turn 证据文件（未重跑）：`/data/s00930307/vad_data_pipline/api_relabel/evals_api/easy_ckpt1370/summary.json`、`.../easy_base/summary.json`、`.../easy_ckpt959/summary.json`、`outputs_rl/logs/easy_J0_summary.json`。

### 12.3 缺失信息与未完成检查

- `B0/config.json` 缺失；无实验代码快照/commit（除 D2 当前代码 vs 原始 zip 的哈希表）；无每轮梯度全局范数/old-vs-replay 误差/五态熵概率日志（除 D2 训练日志有部分新增诊断）；无真实毫秒事件/助手播放状态字段；无 speaker/dialogue/recording ID；无人工事件准确率统计；`audit/relabel_1block_100` 仅有 100 条待听清单（无核验结果）。
- 未做：多卡/DeepSpeed 对比；全参数/backbone 最后若干层梯度诊断（本次仅 state_head）；全量 3,063 事件的五态概率重跑（仅 4×48 固定子集）；S-backchannel/S-barge-in 的概率重跑；真实系统级播放/停声时延评测；D2 之外模型的 Easy-Turn 重跑。
- D2 已完成，最终 dev-100 已写入本报告 §1/§10；后续如需正式筛选仍按计划先做 D3/D4/新方案前不得自动设为基线。

### 12.4 指标口径提醒

- 本文所有 `complete/short early` 百分比以 val short 组 n=984 为分母（如 B0 107/984=10.87%），不是 989；`backchannel recognition`/`idle` 为 evaluation.py 的 `mean(r['recognition'])`/`mean(r['idle'])`；`incomplete interrupt = 1-safe/n`；`barge-in success=hit/n`；dev 文件是贪心闭环五态裸模型，无后处理；Easy-Turn 的 n=400 是 positive/negative 分组分母，不是 800 总样本。
- block_proxy 的 delta 单位是 160ms×块差，不是毫秒；barge-in 的 `hit` 在 block_proxy 中不检查 `delta>=50`，L 恒 0；不要把它当作真实时延意义上的成功。
