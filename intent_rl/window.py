"""首触发分布。仅沿未触发历史展开，最后一项代表漏判。"""
import torch


def distribution(z):
    """在对数域计算每个首触发位置及全程等待的 log 概率。"""
    wait = torch.nn.functional.logsigmoid(-z).cumsum(0)
    before = torch.cat((z.new_zeros(1),wait[:-1]))
    return torch.cat((before + torch.nn.functional.logsigmoid(z),wait[-1:]))


def objective(method, logp, rewards, bc, positions):
    """R2 为窗口似然，R3 为精确期望，R4 只对前两块求梯度。"""
    if method == 'R2':
        return -logp[-1] / len(positions) if bc else -torch.logsumexp(logp[:-1],0)
    return -(logp.exp()*rewards).sum()
