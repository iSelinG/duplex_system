"""固定等待路径上首次插话确认，相对第一个块的可用时刻计时。"""
from ..block_clock import BLOCK_MS
from .config import Confirmation


def trigger(scores, positions, threshold=.8, mode='1', wait=0):
    """额外等待仅用于离线敏感性测试。到期同刻先处理当前块的撤销。"""
    rule = Confirmation(mode, threshold)
    eligible = set(positions)
    age, deadline = 0, None
    for j, score in enumerate(scores):
        now = BLOCK_MS*j
        if deadline is not None and deadline < now:
            return deadline
        age, hit = rule.advance(age, score, j in eligible)
        if not age:
            deadline = None
        if hit and deadline is None:
            deadline = now + wait
        if deadline == now:
            return deadline
    return None
