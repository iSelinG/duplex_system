# plots/ — RL 训练过程可视化

所有图都由 `plot_metrics.py` 从 `outputs_rl/<exp>/metrics.jsonl` 生成，不占 GPU。

```bash
/data/s00930307/conda_envs/vllm_qwen_92/bin/python plots/plot_metrics.py
```

输出在 `plots/figs/`：

| 文件 | 内容 |
|---|---|
| `reward_curves_J0_J1_J3.png` | J0/J1/J3 每轮训练 reward（complete/incomplete/backchannel/barge-in 四类）细线 + 5 轮滑动平均 |
| `loss_curves_J0_J1_J3.png` | policy / KL / CE / total_loss 随轮次变化 |
| `active_groups_J0_J1_J3.png` | 每类场景 active（非零方差）组占比随轮次变化 |
| `dev_comparison_B0_J0_J1_J3.png` | B0 与 J0/J1/J3 最终 dev 指标柱状对比（barge-in success、incomplete interrupt、backchannel interrupt/recognition、complete/short early） |
| `dev50_vs_dev100.png` | J0/J1/J3 在 round 50 与 100 的 dev 指标连线（看是否还在漂移 = 未收敛） |
| `single_scene_curves.png` | 四个单场景消融（S_complete/S_incomplete/S_backchannel/S_barge_in）本场景 reward 与 active 占比 |
| `C1_convergence.png` | C1 最后若干轮 KL / reward / active 组变化（2×3 面板，判断是否收敛） |

说明：当前脚本只画 J0/J1/J3、S_* 与 C1；J3a/J3b/K1/K2/D0/D1 暂未单独画图，其收敛性数字见 `docs_rl/261222_RL实验结果归类汇总.md` §2.9（全部 15 个实验的收敛汇总表）。
