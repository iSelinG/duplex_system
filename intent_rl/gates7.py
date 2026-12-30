"""第七阶段。插话确认与接管 Hold 分离，单位为毫秒。"""
import math
import torch
from .policy import sample_loss


def gate(age, level):
    """0 中断连续计数，1 要三块，2 要两块，3 当块确认。"""
    if not level:
        return 0, False
    return min(2,age+1), age+level >= 3


def trigger(scores, positions, threshold=.8, mode='1', wait=0):
    """硬门控。候选等待期内失去资格则撤销；到期时间必须落在观测窗内。"""
    eligible = set(positions)
    age, deadline = 0, None
    for j,p in enumerate(scores):
        now = 160*j
        if deadline is not None and deadline < now:
            return deadline
        if mode=='dyn':
            level = sum(p>=t for t in (.6,.8,.95))
        else:
            level = 4-int(mode) if p>=threshold else 0
        if j not in eligible:
            level = 0
        age,hit = gate(age,level)
        if not level:
            deadline = None
        if hit and deadline is None:
            deadline = now+wait
        if deadline == now:
            return deadline
    return None


def first_distribution(z,pos,dynamic):
    """对尚未触发的连续长度 0/1/2 递推概率，末项是整窗漏判。"""
    cuts = (.6,.8,.95) if dynamic else (.8,)
    # 对原始 logit 加单位 Logistic 扰动，跨越不同阈值的概率单调递减。
    q = torch.sigmoid(z[:,None]-z.new_tensor([math.log(t/(1-t)) for t in cuts]))
    alive = z.new_tensor([1.,0.,0.])
    hits = []
    for i,j in enumerate(pos):
        if i and j!=pos[i-1]+1:
            alive = torch.stack((alive.sum(),z.new_zeros(()),z.new_zeros(())))
        if dynamic:
            a,b,c = q[i]
        else:
            a = b = q[i,0]
            c = a*0
        hits.append(alive[0]*c+alive[1]*b+alive[2]*a)
        alive = torch.stack((alive.sum()*(1-a),alive[0]*(a-c),alive[1]*(a-b)))
    return torch.stack(hits+[alive.sum()])


def score(ms,cutoff):
    """命中时间奖。分段曲线在 200/400/600/1000 毫秒给 1/.5/0/-.5。"""
    d = max(0,ms)
    if not cutoff:
        return math.exp(-d/800)
    return 1-min(400,max(0,d-200))/400-min(400,max(0,d-600))/800


def gated_loss(z,pos,times,bc,method,trace):
    """按确认后的首次时刻采样四次，避免把候选建立时刻当成已打断。"""
    if not pos:
        return z.sum()*0
    probs = first_distribution(z,pos,method!='R2')
    rewards = [-1.]*len(pos)+[1.] if bc else [score(d,method=='R4') for d in times]+[-1.]
    # 永远不可能命中的位置保留零概率，同时避免 log(0) 的反向传播。
    logp = probs.clamp_min(1e-30).log().masked_fill(probs==0,-torch.inf)
    return sample_loss(logp,z.new_tensor(rewards),4,trace)
