"""只把策略梯度的概率比投影为触发和不触发，回灌仍使用原始五态。"""
import torch
from .events import N


def binary_logp(logs, actions):
    """按实际动作选择 log P(N) 或其余四类联合对数概率，支持单步与批量。"""
    other = torch.logsumexp(logs[..., [0, 2, 3, 4]], dim=-1)
    return torch.where(actions == N, logs[..., N], other)
