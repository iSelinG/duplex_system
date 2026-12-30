"""第七阶段：冻结主干、嵌套小样本、等步数比较和独立策略校准。"""
import argparse
import copy
import json
import math
import random
from pathlib import Path
from statistics import mean

import torch

from .cohorts import choose
from .features import extract, load_model
from .gates7 import trigger
from .phase5 import calibrate, update
from .phase6 import assess, write
from .train import schedule, delay

METHODS = ('S1','G4','G4bal','W4bal','R2','R3','R4')


def subset(bank,n,seed,quality):
    """每来源每类截取相同数量。固定排序种子，先覆盖不同录音再补重复录音。"""
    picked = []
    for src in (0,1):
        for kind in ('BC','BI'):
            pool = [x for x in bank if (x['event']['src'],x['event']['kind'])==(src,kind)]
            random.Random(seed+len(picked)//n).shuffle(pool)
            if quality:
                def rank(x):
                    e = x['event']
                    return quality[(src,e['row'])]
                pool.sort(key=rank,reverse=True)
                seen,first,rest = set(),[],[]
                for x in pool:
                    sid = x['event']['recording_id']
                    (rest if sid in seen else first).append(x)
                    seen.add(sid)
                pool = first+rest
            if len(pool)<n:
                raise ValueError('每个来源与类别的事件不足')
            picked.extend(pool[:n])
    # 恢复原始行序，使 320 条与第五阶段相同。
    return sorted(picked,key=lambda x:(x['event']['src'],x['event']['row']))


def stability(rows):
    """固定开发集最近四个评测点的操作性标准，不把单点稳定称为数学收敛。"""
    last = rows[-4:]
    if len(last)<4 or any(not r['latency_ms'] for r in last):
        return '证据不足'
    def span(values):
        return max(values)-min(values)
    flat = all(span([r[k] for r in last])<=.0250001 for k in ('bc_safe','bi_success','success_600ms'))
    flat &= all(span([r['latency_ms'][i] for r in last])<=80 for i in (0,1))
    losses = [r['intent_bce'] for r in last]
    if flat and span(losses)<=.02*max(mean(losses),1e-9):
        return '开发指标与监督损失趋稳'
    return '仅业务指标趋稳' if flat else '仍有变化或退化'


def fit(model,bank,dev,n,method,args):
    """每个实验重置初始头和优化器，80、160 步来自同一条连续训练轨迹。"""
    folder = Path(args.out)/f'{method}-{4*n}'
    folder.mkdir()
    head = copy.deepcopy(model.intent_head).cpu().requires_grad_(True)
    state = copy.deepcopy(model.state_head).cpu()
    opt = torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=0)
    batches = schedule(bank,args.seed)
    coeff = calibrate(method,head,state,batches,args)
    if coeff is None:
        (folder/'SKIPPED').write_text('事件标定梯度不足')
        return
    torch.manual_seed(args.seed)
    with (folder/'log.jsonl').open('w') as log:
        for step in range(args.updates+1):
            if step:
                if (step-1)%n==0:
                    batches = schedule(bank,args.seed+(step-1)//n)
                row = update(head,state,batches[(step-1)%n],method,args,opt,coeff,step)
                row['epoch'] = step/n
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if step%20==0 or step==args.updates:
                torch.save(head.state_dict(),folder/f'head-{step}.pt')
                assess(head,state,dev,folder,step,args)
                mode = {'R2':'2','R3':'dyn','R4':'dyn'}.get(method,'1')
                with (folder/'matched.jsonl').open('a') as f:
                    for h in (5,40):
                        metrics = next(sweep(head,dev,h,(mode,.8,0)))
                        print(json.dumps(dict(step=step,**metrics)),file=f)
    rows = [json.loads(l) for l in (folder/'summary.jsonl').read_text().splitlines()]
    write(folder/'trend.json',{str(h):{str(r['step']):stability(
        [s for s in rows if s['blocks']==h and s['step']<=r['step']])
        for r in rows if r['blocks']==h and r['step'] in (80,args.updates)} for h in (5,40)})


@torch.no_grad()
def sweep(head,bank,length,only=None):
    """同一批固定等待轨迹回放所有策略。漏检、晚到均计入限时成功率分母。"""
    records = [(x['event']['kind'],delay(x,0),head(x[length]['roll']).flatten().sigmoid().tolist(),
                x[length]['pos']) for x in bank]
    for mode in ('1','2','3','dyn'):
        for threshold in ([.8] if mode=='dyn' else [i/100 for i in range(30,96,5)]):
            for wait in (0,80,160,240):
                if only and (mode,threshold,wait)!=only:
                    continue
                safe,total,times,n = 0,0,[],0
                for kind,start,probs,pos in records:
                    hit = trigger(probs,pos,threshold,mode,wait)
                    if kind=='BC':
                        total += 1
                        safe += hit is None
                    else:
                        n += 1
                        if hit is not None:
                            times.append(start+hit)
                quantiles = torch.tensor(times,dtype=torch.float).quantile(torch.tensor([.5,.9])).tolist() if times else [None,None]
                yield dict(blocks=length,mode=mode,threshold=threshold,wait_ms=wait,bc_n=total,bi_n=n,
                           bc_safe=safe/total,bi_success=len(times)/n,p50=quantiles[0],p90=quantiles[1],
                           mean_ms=mean(times) if times else None,
                           **{f'success_{d}ms':sum(t<=d for t in times)/n for d in (200,400,600,800)})


def main():
    """只接受第四阶段训练和开发清单，策略搜索使用独立的校准事件清单。"""
    p = argparse.ArgumentParser()
    for k in ('root','prior','model','out'):
        p.add_argument('--'+k,required=True)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS[:4]))
    p.add_argument('--sizes',type=int,nargs='+',default=[80,160,320])
    p.add_argument('--quality',help='逐条审核分数 JSONL，字段 src,row,score')
    p.add_argument('--calibration',help='独立校准集 JSONL，每格相同数量，part=dev')
    p.add_argument('--heads',nargs='+',type=Path)
    for k,v in dict(seed=42,updates=160,steps=80,dev=20,lr=.0001).items():
        p.add_argument('--'+k,type=type(v),default=v)
    a = p.parse_args()
    if min(a.steps,a.dev,a.updates,a.lr)<=0 or any(n<4 or n%4 or n>4*a.steps for n in a.sizes):
        p.error('事件数应为4的倍数且不超过基础池')
    if bool(a.heads)!=bool(a.calibration):
        p.error('校准必须同时提供 --heads 与 --calibration')
    a.index = None
    a.threshold = .8
    a.offset = math.log(4.)
    a.model = str(Path(a.model).resolve())
    folder = Path(a.out)
    folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    model = load_model(a.model)
    a.intent_weight = model.config.soulx_intent['loss_weight']
    write(folder/'config.json',json.loads(json.dumps(vars(a),default=str)))
    prior = list(choose(a))
    if a.calibration:
        events = [json.loads(l) for l in Path(a.calibration).read_text().splitlines()]
        if not events or len(events)%4 or any(e['part']!='dev' for e in events):
            p.error('校准清单必须是四格均衡的 dev 格式')
        joined = folder/'joined.jsonl'
        joined.write_text(''.join(json.dumps(dict(e,part='train'))+'\n' for e,_ in prior)+Path(a.calibration).read_text())
        a.prior,a.steps,a.dev = str(joined),a.steps+a.dev,len(events)//4
        rows = [pair for pair in choose(a) if pair[0]['part']=='dev']
        cal = extract(model,rows,expert=True,lengths=(5,10,20,40))
        head = copy.deepcopy(model.intent_head).cpu()
        reference = {}
        with (folder/'sweep.jsonl').open('w') as f:
            for path in [None]+a.heads:
                if path:
                    head.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
                for h in (5,10,20,40):
                    candidates = list(sweep(head,cal,h))
                    for r in candidates:
                        print(json.dumps(dict(head=str(path or 'B4'),**r)),file=f)
                    base = next(r for r in candidates if r['mode']=='1' and r['threshold']==.8 and r['wait_ms']==0)
                    if path is None:
                        reference[h] = base
                    ref = reference[h]
                    valid = [r for r in candidates if r['success_600ms']>=ref['success_600ms']
                             and r['bi_success']>=ref['bi_success'] and r['p50'] is not None
                             and ref['p50'] is not None and r['p50']<=ref['p50'] and r['p90']<=ref['p90']]
                    best = min(valid,key=lambda r:(-r['bc_safe'],-r['success_600ms'],r['p90'],r['p50'])) if valid else None
                    with (folder/'selected.jsonl').open('a') as dst:
                        print(json.dumps(dict(head=str(path or 'B4'),blocks=h,selected=best)),file=dst)
        return
    bank = extract(model,prior,expert=True)
    train = [x for x in bank if x['event']['part']=='train']
    dev = [x for x in bank if x['event']['part']=='dev']
    quality = None
    if a.quality:
        values = [json.loads(l) for l in Path(a.quality).read_text().splitlines()]
        quality = {(e['src'],e['row']):float(e['score']) for e in values}
        if len(quality)!=len(values) or not quality or not all(map(math.isfinite,quality.values())):
            raise ValueError('审核评分重复、为空或非有限')
    for size in a.sizes:
        batch = subset(train,size//4,42,quality)
        write(folder/f'events-{size}.json',[x['event'] for x in batch+dev])
        for method in a.methods:
            fit(model,batch,dev,size//4,method,a)
    (folder/'DONE').write_text('检查各组 SKIPPED 和 trend.json')


if __name__=='__main__':
    main()
