# 数据池定义（2026-12-22 中文数据增强 RL）

- **Pool A — RL Event Pool**：`train_v3_api/train.jsonl`（437,899 条）+ `manifests/v3_api_ready.jsonl`（按 id 关联 screening.state）。事件：complete 431,213 / incomplete 270,115 / backchannel 146,197 / barge-in 1,151（`outputs_rl/data_audit/event_stats.json`）。
- **Pool B — SFT Replay Pool**：checkpoint-1370 的原始 SFT 训练数据 = 同一份 `train_v3_api/train.jsonl`（437,899 条，val 2000 条隔离在外；见 `out_2ep/args.json` 的 dataset）。
- **Pool C — SemanticVAD-ZH Pool**：`outputs_rl/data_pools/semanticvad_zh.jsonl`（2,434 条，从 `/data/c00936624/api_label_v1/soulx_semanticvad.jsonl` 取 `id` 前缀 `zh__`；2.16h；均可用 checkpoint-1370 layout 编码；无 screening→不用于 barge-in RL 事件，只做 CE 监督）。
- 审计：`outputs_rl/data_audit/`（source_stats / state_stats / event_stats / length_stats / duplicate_report / data_audit.md）。
