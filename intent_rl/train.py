"""四态话权头小样本实验。训练、局部开发集和冻结特征一次运行。"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from .events import scan,select,build

METHODS = 'S1 S2 R0 R1 R8 R2 R3 R4 R1short R3short'.split()


def schedule(bank,seed):
    """每步每来源各一条 BC 和 BI，所有实验顺序一致。"""
    rng = random.Random(seed)
    groups = []
    for src in (0,1):
        for k in ('BC','BI'):
            group = [x for x in bank if x['event']['src']==src and x['event']['kind']==k
                     and x['event']['part']=='train']
            rng.shuffle(group)
            groups.append(group)
    return list(zip(*groups))


def delay(x,j):
    """局部块可用时间相对真实起点，缺毫秒标注时按事件首块起点估算。"""
    e = x['event']
    return (e['start']+j+1)*160+40-e.get('onset_ms',e['start']*160)


def losses(head,state,batch,length,method,args):
    """教师监督与贪心历史专项损失共用同一事件。仅话权头有梯度。"""
    from .reward import event_loss
    import torch
    import torch.nn.functional as F
    ce,bce,aux,traces = [],[],[],[]
    for x in batch:
        f = x[length]
        y = x['target']
        valid = y != -100
        ce.append(F.cross_entropy(state(f['teacher']),x['state'],reduction='sum'))
        bce.append(F.binary_cross_entropy_with_logits(
            head(f['teacher']).flatten()[valid],y[valid].float(),reduction='sum'))
        if method.startswith('R'):
            pos = f['pos']
            z = head(f['roll']).flatten()-args.offset
            trace = dict(event=x['event'],positions=pos)
            aux.append(event_loss(method.removesuffix("short"),z,pos,x['event']['kind']=='BC',
                                  [delay(x,j) for j in pos],trace))
            traces.append(trace)
    count = sum(len(x['state']) for x in batch)
    base = (sum(ce)+args.intent_weight*sum(bce))/count
    return base,sum(aux)/len(batch) if aux else base*0,traces


def norm(loss,head):
    """求裁剪前的分类头梯度范数。"""
    import torch
    return torch.cat([g.flatten() for g in torch.autograd.grad(
        loss,tuple(head.parameters()),retain_graph=True)]).norm().item()


def evaluate(head,dev,length,offset,*,shared_policy=False):
    """事件开始时未持权。硬阈值首次命中，未命中也保留在统计分母中。"""
    import torch
    start = time.monotonic()
    results,bc,bi,times = [],[],[],[]
    with torch.no_grad():
        for x in dev:
            f = x[length]
            z = head(f['roll']).flatten()
            if shared_policy:
                from soulx_swift.policy.replay import trigger
                ms = trigger(z.sigmoid().tolist(),f['pos'])
                hit = None if ms is None else ms//160
            else:
                hit = next((j for j in f['pos'] if z[j]>=offset),None)
            d = None if hit is None else delay(x,hit)
            if x['event']['kind']=='BC':
                bc.append(hit is None)
            else:
                bi.append(hit is not None)
                if d is not None:
                    times.append(d)
            results.append(dict(event=x['event'],first=hit,delay_ms=d,eligible=len(f['pos']),
                                intent=z.sigmoid().tolist()))
    return dict(bc_safe=sum(bc)/len(bc),bi_success=sum(bi)/len(bi),bc_n=len(bc),bi_n=len(bi),
                latency_ms=torch.tensor(times,dtype=torch.float).quantile(torch.tensor([.5,.9])).tolist()
                if times else None,mean_ms=sum(times)/len(times) if times else None,
                no_eligible=sum(not r['eligible'] for r in results),seconds=time.monotonic()-start),results


def run(args):
    """一次载入模型，所有实验从相同初始头独立开始，保存可回装的增量权重。"""
    import torch
    from .features import extract,load_model
    from statistics import median
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    model = load_model(args.model)
    args.model = str(Path(args.model).resolve())
    args.intent_weight = model.config.soulx_intent['loss_weight']
    args.offset = math.log(args.threshold/(1-args.threshold))
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    start = time.monotonic()
    bank = extract(model,select(args.root,args.index,args.steps,args.dev,args.seed))
    print('缓存耗时',time.monotonic()-start,flush=True)
    (out/'events.jsonl').write_text(''.join(json.dumps(x['event'])+'\n' for x in bank))
    batches = schedule(bank,args.seed)
    assert len(batches)==args.steps
    dev = [x for x in bank if x['event']['part']=='dev']
    initial = copy.deepcopy(model.intent_head).cpu()
    state = copy.deepcopy(model.state_head).cpu()
    del model
    for method in ['B4short','B4long']+args.methods:
        length = 5 if method in ('B4short','S1','R1short','R3short') else 40
        folder = out/method
        folder.mkdir()
        head = copy.deepcopy(initial).requires_grad_(True)
        opt = torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=0)
        beta = 0.
        if method.startswith('R'):
            torch.manual_seed(args.seed)
            scales = []
            for batch in batches[:8]:
                base,extra,_ = losses(head,state,batch,length,method,args)
                scales.append((norm(base,head),norm(extra,head)))
            den = median(v for _,v in scales)
            if den < 1e-8:
                (folder/'SKIPPED').write_text('事件梯度中位数过低 '+str(scales))
                print(method,'跳过，事件梯度不足',flush=True)
                continue
            beta = min(1.,args.ratio*median(u for u,_ in scales)/den)
        torch.manual_seed(args.seed)
        with (folder/'log.jsonl').open('w') as log:
            for step,batch in enumerate([None]+batches):
                record = dict(step=step,beta=beta)
                if step:
                    base,extra,traces = losses(head,state,batch,length,method,args)
                    opt.zero_grad()
                    record.update(sft=base.item(),event_loss=extra.item(),trace=traces,
                                  sft_grad=norm(base,head),event_grad=norm(extra,head))
                    (base+beta*extra).backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                    opt.param_groups[0]['lr'] = args.lr*min(1.,step/5)
                    opt.step()
                if step%20==0 or step==args.steps:
                    metrics,rows = evaluate(head,dev,length,args.offset)
                    record['dev'] = metrics
                    print(method,step,metrics,flush=True)
                    (folder/f'dev-{step}.json').write_text(json.dumps(rows))
                    torch.save(head.state_dict(),folder/f'head-{step}.pt')
                print(json.dumps(record),file=log,flush=True)
                if method.startswith('B4'):
                    break


def main():
    """无模型时也能独立检查 P0 文件字段。"""
    p = argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--build')
    p.add_argument('--audit',action='store_true')
    for key in ('model','index','out'):
        p.add_argument('--'+key)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    for key,value in dict(steps=80,dev=20,seed=42,lr=1e-4,ratio=.2,threshold=.8).items():
        p.add_argument('--'+key,type=type(value),default=value)
    args = p.parse_args()
    if args.audit:
        return scan(args.root)
    if args.build:
        return build(args.root,args.build)
    if not (args.model and args.index and args.out and 0<args.threshold<1):
        p.error('检查 model/index/out 和 threshold')
    run(args)


if __name__=='__main__':
    main()
