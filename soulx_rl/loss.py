"""五态动作空间的策略损失、参考策略约束和可选监督损失。"""
import torch
import torch.nn.functional as F
from .policy import replay
from .action_projection import binary_logp


def supervised_loss(model, ids, labels, layout):
    """用真实标注历史算逐块交叉熵。独立于采样轨迹，默认仅 J3 使用。"""
    logs = replay(model, ids, labels, layout)
    return F.nll_loss(logs, torch.tensor(labels, device=logs.device))


def grpo_loss(model, trajectory, layout, beta=.02, epsilon=.2, temperature=1.):
    """回放固定动作，按有效位置平均裁剪损失与精确五类 KL，同时返回两个日志分项。"""
    t = trajectory
    logs = replay(model,t["ids"],t["actions"],layout,temperature)
    idx = torch.tensor(t["actions"],device=logs.device)
    chosen = binary_logp(logs,idx) if t.get("project") else logs.gather(-1,idx[:,None]).squeeze(-1)
    # 旧概率固定两次更新，当前概率保留梯度。取概率只使用 0～4。
    ratio = (chosen-t["old"].to(logs.device)).exp()
    unclipped = ratio*t["adv"]
    clipped = ratio.clamp(1-epsilon,1+epsilon)*t["adv"]
    mask = t["result"]["positions"]
    policy = -torch.minimum(unclipped,clipped)[mask].mean()
    if not beta and "ref" not in t:
        return policy, policy.detach(), policy.detach().new_zeros(())
    # 对五个动作求和得到 KL(当前策略 || 冻结 SFT)，随后只在评分位置取均值。
    kl = (logs.exp()*(logs-t["ref"].to(logs.device))).sum(-1)[mask].mean()
    return policy+beta*kl, policy.detach(), kl.detach()
