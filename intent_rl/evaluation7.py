"""独立加载话权头进行固定历史回放、指标汇总及策略校准。"""
import copy
import json
from pathlib import Path
from statistics import mean

import torch

from soulx_swift.policy.replay import trigger
from .cohorts import choose
from .features import extract
from .phase6 import assess, write
from .train import delay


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


def calibrate_policies(model, prior, folder, a):
    """仅用独立校准集筛选策略，不访问测试结果。"""
    events = [json.loads(l) for l in Path(a.calibration).read_text().splitlines()]
    if not events or len(events)%4 or any(e['part']!='dev' for e in events):
        raise ValueError('校准清单必须是四格均衡的 dev 格式')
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


@torch.no_grad()
def evaluate_run(model, dev, source, output, args):
    """从磁盘加载各检查点。重评写入新目录，原训练结果保持不变。"""
    head = copy.deepcopy(model.intent_head).cpu()
    state = copy.deepcopy(model.state_head).cpu()
    for group in sorted(source.glob('*-[0-9]*')):
        if not group.is_dir() or (group/'SKIPPED').exists():
            continue
        folder = output/group.name
        if output != source:
            folder.mkdir()
        mode = '1'  # 本轮所有训练方法统一单块确认，仅正式接管评测改变 Hold
        paths = sorted(group.glob('head-*.pt'),key=lambda f:int(f.stem.split('-')[1]))
        if not paths:
            raise ValueError(f'缺少模型权重 {group}')
        for path in paths:
            step = int(path.stem.split('-')[1])
            head.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            assess(head,state,dev,folder,step,args,shared_policy=True)
            with (folder/'matched.jsonl').open('a') as f:
                for h in (5,40):
                    metrics = next(sweep(head,dev,h,(mode,.8,0)))
                    print(json.dumps(dict(step=step,**metrics)),file=f)
        rows = [json.loads(l) for l in (folder/'summary.jsonl').read_text().splitlines()]
        write(folder/'trend.json',{str(h):{str(r['step']):stability(
            [s for s in rows if s['blocks']==h and s['step']<=r['step']])
            for r in rows if r['blocks']==h and r['step'] in (80,args.updates)} for h in (5,40)})
