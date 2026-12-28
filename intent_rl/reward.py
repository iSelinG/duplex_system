"""BC/BI 事件奖励及损失分发。"""
from .window import distribution, objective
from .policy import sample_loss


def values(bc, delays, timed=True):
    """最后一个奖励对应整个窗口都未取得话权。"""
    if bc:
        return [-1.0]*len(delays)+[1.0]
    return [1.0-0.5*min(max(d,0)/480,1) if timed else 1.0 for d in delays]+[-1.0]


def event_loss(method, logits, positions, bc, delays, trace):
    """无资格窗保留在分母中，不虚构触发位置。"""
    if not positions:
        return logits.sum()*0
    z = logits[positions]
    if method == 'R4':
        # 未来块仍用于估计回报，但不在这些位置直接更新。
        z = z.where(z.new_tensor(positions)<2,z.detach()) + z.sum()*0
    logp = distribution(z)
    r = z.new_tensor(values(bc,delays,method != 'R0'))
    if method in ('R0','R1','R8'):
        return sample_loss(logp,r,8 if method=='R8' else 4,trace)
    return objective(method,logp,r,bc,positions)
