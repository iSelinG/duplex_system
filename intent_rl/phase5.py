"""冻结主干，比较相同事件下的时间监督、采样策略梯度和精确期望。"""
import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path
from statistics import median

import torch
from .cohorts import choose
from .decay import loss_parts
from .features import extract,load_model
from .train import evaluate,schedule

DIRECT = ['S1','S3','S4']+[f'{k}{i}' for k in 'GW' for i in range(7)]+['G4bal','W4bal']
SECOND = {'P0':'S1','P1':'S4','P2':'G4','P3':'W4'}


def grad(loss,head):
    """只读测量线性头上裁剪前的向量。"""
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss,tuple(head.parameters()),retain_graph=True)])


def calibrate(method,head,state,batches,args):
    """前八批测梯度。平衡版各类目标为监督范数的10%，不放大接近零的信号。"""
    if method.startswith('S'):
        return 0.,0.
    samples = []
    torch.manual_seed(args.seed)
    for batch in batches[:8]:
        base,b,c,_ = loss_parts(head,state,batch,method,args)
        samples.append([grad(x,head).norm().item() for x in (base,b,c,b+c)])
    s,bc,bi,total = [median(col) for col in zip(*samples)]
    balanced = method.endswith('bal')
    if min(bc,bi) < 1e-8 and balanced or total < 1e-8:
        return None
    if balanced:
        return min(1.,.1*s/bc),min(1.,.1*s/bi)
    return (min(1.,.2*s/total),)*2


def update(head,state,batch,method,args,opt,coeff,step):
    """每四事件一次 AdamW，同时记录 BC 和 BI 的相互影响。"""
    opt.zero_grad()
    base,b,c,row = loss_parts(head,state,batch,method,args)
    gs,gb,gi = (grad(x,head) for x in (base,b,c))
    u,v = coeff
    loss = base+u*b+v*c
    row.update(step=step,loss=loss.item(),sft=base.item(),beta_bc=u,beta_bi=v,
               bc_loss=b.item(),bi_loss=c.item(),bc_grad=gb.norm().item(),bi_grad=gi.norm().item(),
               sft_grad=gs.norm().item(),weighted_ratio=((u*gb+v*gi).norm()/gs.norm().clamp_min(1e-12)).item(),
               cosine=torch.cosine_similarity(gb,gi,dim=0).item() if gb.norm()*gi.norm()>0 else None)
    loss.backward()
    row['grad_before_clip'] = torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True).item()
    row['lr'] = opt.param_groups[0]['lr'] = args.lr*min(1.,step/5)
    opt.step()
    return row


def assess(head,dev,folder,step,args,summary):
    """同一权重交叉评估两种历史，另存每事件结果，分母含无资格事件。"""
    torch.save(head.state_dict(),folder/f'head-{step}.pt')
    for length in (5,40):
        metrics,rows = evaluate(head,dev,length,args.offset)
        p50,p90 = metrics.pop('latency_ms') or (None,None)
        result = dict(method=folder.name,step=step,blocks=length,p50=p50,p90=p90,**metrics)
        summary.writerow(result)
        (folder/f'dev-{step}-h{length}.json').write_text(json.dumps(rows))
        if length==5:
            print(result,flush=True)


def main():
    """A 组从原始头启动，P 组共用同一个 S1 终点和独立追加数据。"""
    p = argparse.ArgumentParser()
    for name in ('root','model','prior','out'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--index',help='只有启用第二阶段时才传入候选事件全集')
    p.add_argument('--methods',nargs='+',choices=DIRECT,default=DIRECT)
    for k,v in dict(steps=80,dev=20,seed=42,threshold=.8,lr=.0001).items():
        p.add_argument('--'+k,type=type(v),default=v)
    args = p.parse_args()
    if not 0<args.threshold<1 or min(args.lr,args.steps,args.dev)<=0 or len(set(args.methods))!=len(args.methods):
        p.error('阈值、步数、样本数、学习率或方法列表非法')
    if args.index and 'S1' not in args.methods:
        p.error('两阶段需要 S1')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.model = str(Path(args.model).resolve())
    args.offset = math.log(args.threshold/(1-args.threshold))
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    model = load_model(args.model)
    args.intent_weight = model.config.soulx_intent['loss_weight']
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    start = time.monotonic()
    bank = extract(model,choose(args),expert=True)
    print('特征耗时',time.monotonic()-start,flush=True)
    (out/'events.jsonl').write_text(''.join(json.dumps(x['event'])+'\n' for x in bank))
    initial = copy.deepcopy(model.intent_head).cpu()
    state = copy.deepcopy(model.state_head).cpu()
    del model
    dev = [x for x in bank if x['event']['part']=='dev']
    batches = schedule(bank,args.seed)
    later = schedule([dict(x,event=dict(x['event'],part='train')) for x in bank
                      if x['event']['part']=='next'],args.seed)
    if len(batches)!=args.steps or (args.index and len(later)!=args.steps):
        raise RuntimeError('实际批数与计划不符')
    with (out/'summary.csv').open('w',newline='',buffering=1) as f:
        summary = csv.DictWriter(f,fieldnames='method step blocks p50 p90 bc_safe bi_success bc_n bi_n mean_ms no_eligible seconds'.split())
        summary.writeheader()
        for name in ['B4']+args.methods+(list(SECOND) if args.index else []):
            folder = out/name
            folder.mkdir()
            second = name in SECOND
            method = SECOND.get(name,name)
            data = later if second else batches
            head = copy.deepcopy(initial).requires_grad_(True)
            if second:
                head.load_state_dict(torch.load(out/'S1'/f'head-{args.steps}.pt',weights_only=True,map_location='cpu'))
            assess(head,dev,folder,0,args,summary)
            if name=='B4':
                continue
            coeff = calibrate(method,head,state,data,args)
            if coeff is None:
                (folder/'SKIPPED').write_text('梯度标定不足')
                print(name,'SKIPPED',flush=True)
                continue
            torch.manual_seed(args.seed)
            opt = torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=0)
            with (folder/'log.jsonl').open('w') as log:
                for step,batch in enumerate(data,1):
                    row = update(head,state,batch,method,args,opt,coeff,step)
                    print(json.dumps(row,allow_nan=False),file=log,flush=True)
                    if step%20==0 or step==args.steps:
                        assess(head,dev,folder,step,args,summary)
    (out/'DONE').write_text('检查 SKIPPED 和 summary.csv 后再选型')


if __name__=='__main__':
    main()
