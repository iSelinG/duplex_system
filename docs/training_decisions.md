# 训练取舍：先验证监督和闭环，再考虑改 loss

2026-11-26 的工程判断：生产基线保持**可信标签上的普通五分类 CE**。当前没有真实数据对照实验能证明加权 CE、Focal、混淆代价或 Transition 优于它。已有开关仅保留作消融实验；不新增或默认启用额外 loss。

## 判断依据与边界

本地生成与打标代码有两条不同路径：

- `duplex_corpus_factory/duplex_factory/soulx_labels.py` 把构造出的 turn end 当作 complete、计划中的 thinking pause 当作 incomplete，声明 `silver_constructed` 和 `semantic_prefix_verified=False`。这描述生成意图，不等于模型仅凭当时可见音频一定能判断出来。应抽查同前缀、不同后续意图的样本，而不是把所有生成标签直接视为错误。
- `asr_alignment_pipeline` 的 dense 模式在教师分歧、观察不足等情况下仍输出兜底五态，并通过 `label_source` / `quality_flags` 留证；strict 模式才保留 `block_loss_mask=0`。dense 数据不因此自动被屏蔽，训练器不会擅自推翻打标决策。
- 新的 Swift 入口此前只接收五态，未接通已有的 masked 输入契约。这是可直接修复的问题，比新增损失函数更有依据。

complete/incomplete 的关键是决策时点可用的语义证据，不能拿“后来又说话”“文件结束”“合成脚本轮次结束”直接替代。BC 如果依赖助手正在说什么，而模型只输入用户声道，部分歧义来自输入信息不足；增加损失权重不会补出缺失信息。以上是基于代码的风险判断，尚未量化各因素对实际效果的贡献。

## 本次实际修改

1. **普通 CE 直接路径**：默认配置直接执行 `cross_entropy(..., reduction='sum') / 有效状态目标数`；跨卡与梯度累积归一化沿用已验证的 Swift 接口。
2. **明确的可信标签契约**：支持现有 `<|padding|>` 输入占位及 `block_loss_mask`。未知状态不是第六类；其 target 为 -100。保留原来的两音频码和 160 ms 时间轴，不把被拒绝的 complete/incomplete 候选写回历史，也不把整个 audio block 删掉。
3. **转换时核对 mask**：mask=0 必须对应占位 token，mask=1 必须对应五态；全无可信目标样本报错。仅屏蔽 loss、却继续把被否决状态放进输入的做法会污染后续训练，因此明确拒绝。
4. **数据完整性**：保留对话/录音/来源/打标策略元数据，支持 JSONL、Parquet 和原 HF 训练目录。超长样本默认报错，要求上游合理切片；只有显式 `--allow-truncation` 才截断完整尾块并计数。转换原子写出，失败不留下可被误当成完整数据的半成品。
5. **验证隔离**：正式启动要求 `VAL_DATA`；行级随机切分仅在显式 `ALLOW_RANDOM_SPLIT=1` 时使用。新增 `audit_data` 检查原录音/对话 group、音频哈希和 ID 的跨 split 重叠，并报告状态频次、转移、mask 和来源分布。
6. **定位历史依赖**：闭环评估同时报告 teacher-forced 与自回灌结果，采用同一状态解码规则。未知参考块不计分，事件匹配不跨未知区间，也不会将未知块后的第一个观测帧误认作已知起点。

没有改写生成管线的 dense 默认行为，没有按未校准的教师 confidence 自动给样本加权，没有把所有分歧统一丢弃。困难样本不等于坏标签；应先复核或保留明确的标注不确定性。

## 我会按这个顺序做实验

| 次序 | 实验 | 要解决的问题 |
|---|---|---|
| A | 普通 CE，固定独立真实验证集与解码规则 | 建立可以信任的基线 |
| B | 仍用 CE，修正时轴/码本对应、决策观察截止点和有证据的错误标签 | 判断监督错误是否主导 |
| C | 仍用 CE，控制来源占比，补真实停顿、短反馈、噪声和困难反例 | 判断生成分布是否覆盖真实场景 |
| D | 仅在闭环明显劣于 teacher-forced 时，另做历史状态扰动/回灌训练消融 | 判断训练历史与部署历史差异；不先叠 loss |
| E | 已确认少数类召回受样本量限制后，单独试温和类别权重 | 确认收益是否来自重分配监督预算 |

所有方案保持训练数据版本、有效目标数/优化步预算、种子集合、验证集、解码规则一致。来源均衡采样与类别加权分开测；避免重复补偿。除 frame macro-F1，还看 complete 误触发、complete 漏检、incomplete 被提前接话、BC 召回、事件 F1 和延迟。小样本最好按对话做配对 bootstrap 或至少多种子复核，不依据一次曲线宣布收益。

数据生成上，最优先增加的是：同一音色/噪声条件下语义完整与未完整的停顿对照、短“嗯/对/好”作为反馈与接话的对照、自然非事件静音、口误/修正/犹豫、不同说话人/场景的真实验证样本。保留正常静音比例；不要为了平衡五态而造出与线上完全不同的先验。标注抽检只提供模型实际可见前缀与同等 lookahead，明确记录“语义无法判定”，不要借助完整后文强判。

## 为什么暂不选这些 loss

| 项目 | 本次取舍 | 重新考虑的证据 |
|---|---|---|
| 加权 CE | 默认关；它改变各类有效监督预算，旧 loss_rate 不直接搬用 | 可信标签下少数类召回仍差，且不是来源/标注差异造成 |
| Focal | 默认关；高损失可能是难例，也可能是错标/不可判定 | 大量简单 idle 的梯度主导有证据，且抽查排除了高损失错标 |
| 混淆代价 | 默认关；它改变风险偏好和决策分布 | 先明确不可接受的误接话成本，比较验证集阈值调整与训练代价修改 |
| Transition | 默认关；当前开关只是切换帧加权，不是转移正则 | 边界标注已对齐、可重复验证，事件延迟问题仍存在 |

[Focal Loss 原论文](https://arxiv.org/abs/1708.02002) 的直接证据是密集目标检测中的极端前景/背景不平衡，不能据此推出本任务必有收益。[Arpit 等关于记忆的研究](https://arxiv.org/abs/1706.05394) 表明网络能记忆噪声，且真实数据与噪声的学习行为不同；“强调高损失可能强调噪声”在这里是需要用标签抽查验证的工程推断，不是我们已经测得的结论。

## 使用

```bash
# 先分别按原始录音/会话划分，再转换。group 字段不能用切片 ID 冒充。
python -m soulx_swift.convert_data --input train.parquet --model MODEL_DIR --output train.jsonl
python -m soulx_swift.convert_data --input val.parquet --model MODEL_DIR --output val.jsonl
python -m soulx_swift.audit_data --train train.jsonl --val val.jsonl \
  --model MODEL_DIR --group-key recording_id --output audit.json

# config/swift_loss.json 为纯 CE；已有模型若携带实验性 loss，用该环境变量显式覆盖。
SOULX_LOSS_CONFIG=config/swift_loss.json \
MODEL=MODEL_DIR TRAIN_DATA=train.jsonl VAL_DATA=val.jsonl \
NPROC_PER_NODE=8 DEEPSPEED=zero2 bash launch_swift.sh
```

`audit_data` 只能检查结构、已提供的身份字段和分布，不能验证语义真值或排除未标识的近重复。上传包不包含生成服务、真实数据和模型权重；它消费现有 SoulX sequence/GLM code 合约。
