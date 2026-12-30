"""第五阶段。所有训练法共用同一个时延函数，避免奖励实现不一致。"""
import math
import torch
from torch.nn import functional as F
from .window import distribution
from .policy import sample_loss
from .train import delay


def curve(i, ms):
    """成功的 BI 奖励，时间单位为毫秒。"""
    d = max(0.,ms)
    if i == 0:
        return 1.
    if i == 1:
        return 1-.5*min(d/480,1)
    if i == 2:
        return 1-.9*min(d/1600,1)
    if i in (3,4,5):
        return math.exp(-d/{3:400,4:800,5:1200}[i])
    if i == 6:
        return 1/(1+d/800)
    raise ValueError(i)


def objective(z, times, bc, family, i, trace):
    """G 按首次触发位置抽样，W 对同一个结果空间精确求期望。"""
    if not times:
        return z.sum()*0
    logp = distribution(z)
    r = z.new_tensor(([-1.]*len(times)+[1.]) if bc else
                     [curve(i,d) for d in times]+[-1.])
    if family == 'G':
        return sample_loss(logp,r,4,trace)
    return -(logp.exp()*r).sum()


def loss_parts(head, state, batch, method, args):
    """复用原始教师标签，分别返回监督、BC 和 BI 两类事件项。"""
    ce, bce, weights, traces = [], [], [], []
    aux = {'BC':[], 'BI':[]}
    family = method[0]
    idx = int(method[1])
    for x in batch:
        f = x[5]
        y = x['target']
        valid = y != -100
        kind = x['event']['kind']
        ce.append(F.cross_entropy(state(f['teacher']), x['state'], reduction='sum'))
        logits = head(f['teacher']).flatten()
        bce.append(F.binary_cross_entropy_with_logits(logits[valid], y[valid].float(), reduction='none'))
        w = torch.ones_like(logits)
        if kind == 'BI' and method in ('S3','S4'):
            w += 2*w.new_tensor([curve(2 if method=='S3' else 4, delay(x,j)) for j in range(len(y))])
        weights.append(w[valid])
        if family in ('G','W','R'):
            pos = f['pos']
            z = head(f['roll']).flatten()[pos]-args.offset
            times = [delay(x,j) for j in pos]
            trace = dict(event=x['event'],positions=pos,delays=times)
            if family == 'R':
                from .gates7 import gated_loss
                aux[kind].append(gated_loss(z+args.offset,pos,times,kind=='BC',method,trace))
            else:
                aux[kind].append(objective(z,times,kind=='BC',family,idx,trace))
            traces.append(trace)
    count = sum(len(x['state']) for x in batch)
    w = torch.cat(weights)
    # 保持与原始有效状态数分母相同的尺度，仅改变有效标签的相对权重。
    intent = (torch.cat(bce)*w/w.mean()).sum()/count
    state_ce = sum(ce)/count
    base = state_ce+args.intent_weight*intent
    return (base, *(sum(aux[k])/len(batch) if aux[k] else base*0 for k in ('BC','BI')),
            dict(state_ce=state_ce.item(),intent_bce=intent.item(),trace=traces))
