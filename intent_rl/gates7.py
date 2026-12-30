"""第七阶段。插话确认与接管 Hold 分离，单位为毫秒。"""
import math
import torch
from .policy import sample_loss
from soulx_swift.policy.config import CUTS, THRESHOLD
from soulx_swift.policy.replay import trigger  # 兼容原导入


def first_distribution(z,pos,dynamic):
    """对尚未触发的连续长度 0/1/2 递推概率，末项是整窗漏判。"""
    cuts = CUTS if dynamic else (THRESHOLD,)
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
