"""沿一条闭环采样历史计算窗口似然，保留状态回灌，历史本身不求导。"""
import torch
from .events import N


def window_loss(logs, event):
    """按首个 N 的互斥位置求和，避免 1-连乘 在小概率下舍入为零。"""
    if event.kind not in ("BC", "BI") or not event.window:
        raise ValueError("需要非空 BC/BI 窗口")
    w = logs[list(event.window)].float()
    # 直接合并其他四类，避免 p(N) 接近 1 时 log(1-p) 溢出。
    stay = torch.logsumexp(w[:, [0, 2, 3, 4]], dim=-1)
    if event.kind == "BC":
        return -stay.sum()
    prefix = torch.cat([stay.new_zeros(1), stay.cumsum(0)[:-1]])
    first = prefix + w[:, N]
    if event.times:
        # 过早触发会使事件失败，仍须计入后续位置的生存概率。
        valid = [i for i, b in enumerate(event.window) if event.times[b] >= event.gold_ms + 50]
        if not valid:
            raise ValueError("BI 缺少可命中的位置")
        first = first[valid]
    return -torch.logsumexp(first, dim=0)
