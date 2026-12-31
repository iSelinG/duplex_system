"""第六阶段：等步数数据对照、多轮训练及最后若干层联合增训。"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from .cohorts import choose
from .decay import loss_parts
from .features import extract, load_model
from .phase5 import calibrate
from .train import delay, evaluate, schedule


def write(path, obj):
    """只写入本次新建的目录，禁止非有限日志值。"""
    path.write_text(json.dumps(obj, allow_nan=False, indent=2))


def configure(model, depth):
    """冻结嵌入、四态头和其余主干层。保持评估模式，允许指定参数求导。"""
    layers = model.model.layers
    if not 0 <= depth <= min(2, len(layers)):
        raise ValueError('只支持解冻最后 0、1 或 2 层')
    model.eval().requires_grad_(False)
    model.intent_head.requires_grad_(True)
    if depth:
        layers[-depth:].requires_grad_(True)
    return {k:v for k,v in model.named_parameters() if v.requires_grad}


def restore(path):
    """严格校验增量键名，导出时一并恢复主干和话权头。"""
    cfg = json.loads(path.parent.joinpath('config.json').read_text())
    model = load_model(cfg['model'])
    if 'scope' in cfg:
        from .protect9 import select
        params = select(model, cfg['scope'])
    else:
        params = configure(model, cfg['depth'])
    delta = torch.load(path, map_location='cpu', weights_only=True)
    if delta.keys() != params.keys():
        raise ValueError('不完整的第六阶段权重')
    with torch.no_grad():
        for key, value in delta.items():
            if value.shape != params[key].shape:
                raise ValueError(key)
            params[key].copy_(value)
    return model.requires_grad_(False)


def assess(head, state, dev, folder, step, args, *, shared_policy=False):
    """两种前缀各自统计全部插话作分母的限时成功率，另保留原事件成功率。"""
    with torch.no_grad():
        for length in (5,40):
            metrics, rows = evaluate(head, dev, length, args.offset, shared_policy=shared_policy)
            for limit in (200,400,600,800):
                hits = sum(r['event']['kind']=='BI' and r['delay_ms'] is not None
                           and r['delay_ms'] <= limit for r in rows)
                metrics[f'success_{limit}ms'] = hits / metrics['bi_n']
            # 用固定开发集计算教师历史下的监督损失，按有效块数汇总。
            blocks = sum(len(x['state']) for x in dev)
            for key in ('intent_bce','state_ce'):
                metrics[key] = 0.
            for x,r in zip(dev,rows):
                pos = x[length]['pos']
                r['eligible_positions'] = pos
                r['first_nonidle_ms'] = delay(x,pos[0]) if pos else None
                first = next((j for j,v in enumerate(r['intent']) if v>=args.threshold),None)
                r['first_intent_ms'] = delay(x,first) if first is not None else None
                _,_,_,log = loss_parts(head,state,[{**x,5:x[length]}],'S1',args)
                for key in ('intent_bce','state_ce'):
                    metrics[key] += log[key]*len(x['state'])/blocks
            write(folder/f'dev-{step}-h{length}.json',rows)
            report = dict(step=step, blocks=length, **metrics)
            with (folder/'summary.jsonl').open('a') as f:
                print(json.dumps(report,allow_nan=False),file=f)
            print(report,flush=True)


def run(args):
    """每轮重新打乱四个来源类别桶，主干变化时废弃全部旧特征。"""
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    folder = Path(args.out)
    folder.mkdir(parents=True,exist_ok=False)
    args.model = str(Path(args.model).resolve())
    model = load_model(args.model)
    args.intent_weight = model.config.soulx_intent['loss_weight']
    args.offset = math.log(args.threshold/(1-args.threshold))
    training_only = hasattr(args,'scope')
    if training_only:
        from .protect9 import select, reference, preservation
        select(model,args.scope)
    else:
        configure(model,args.depth)
    # 复用第五阶段 CPU 话权损失和采样随机流。跨设备拷贝保留主干梯度。
    head = model.intent_head.cpu()
    state = copy.deepcopy(model.state_head).cpu()
    params = {k:v for k,v in model.named_parameters() if v.requires_grad}
    trunk = [v for k,v in params.items() if k.startswith('model.layers.')]
    groups = [dict(params=list(head.parameters()),lr=args.lr)]
    if args.depth:
        groups.append(dict(params=trunk,lr=args.backbone_lr))
    opt = torch.optim.AdamW(groups,weight_decay=0)
    write(folder/'config.json',dict(**vars(args),trainable=list(params),
          count=sum(p.numel() for p in params.values())))
    rows = list(choose(args))
    if training_only:
        rows = [r for r in rows if r[0]['part']=='train']
    start = time.monotonic()
    bank = extract(model,rows,expert=True,lengths=(5,) if training_only else (5,40))
    print('初始特征秒数',time.monotonic()-start,flush=True)
    with (folder/'events.jsonl').open('w') as f:
        for x,raw in zip(bank,rows):
            print(json.dumps(x['event']),file=f)
            x['raw'] = raw
            if training_only and args.protect:
                x['reference'] = reference(model,raw)
            if x['event']['part']=='next':
                x['event'] = dict(x['event'],part='train')
    dev = [x for x in bank if x['event']['part']=='dev']
    dev_rows = [x['raw'] for x in dev]
    coeff = calibrate(args.method,head,state,schedule(bank,args.seed),args)
    if coeff is None:
        raise RuntimeError('前八批事件梯度不足，无法标定，禁止以纯监督替代')
    u,v = coeff
    torch.manual_seed(args.seed)

    def checkpoint(step):
        """保存全部可训练参数，解冻组每个检查点重新执行开发集自反馈。"""
        t = time.monotonic()
        torch.save({k:p.detach().cpu() for k,p in params.items()},folder/f'delta-{step}.pt')
        if training_only:
            return
        fresh = extract(model,dev_rows,expert=True,quiet=True) if args.depth and step else dev
        assess(head,state,fresh,folder,step,args)
        print('检查点及评测秒数',step,time.monotonic()-t,flush=True)

    checkpoint(0)
    step = 0
    with (folder/'log.jsonl').open('w') as log:
        for epoch in range(1,args.epochs+1):
            batches = schedule(bank,args.seed+epoch-1)
            if len(batches)!=args.steps+args.extra:
                raise ValueError('实际配额不匹配')
            for i,batch in enumerate(batches,1):
                step += 1
                t = time.monotonic()
                opt.zero_grad(set_to_none=True)
                original = batch
                if args.depth:
                    batch = extract(model,[x['raw'] for x in batch],expert=True,lengths=(5,),
                                    live=True,supervised=args.method=='S1',quiet=True)
                base,b,c,row = loss_parts(head,state,batch,args.method,args)
                loss = base+u*b+v*c
                if training_only and args.protect:
                    anchor = preservation(model,original)
                    row['state_kl'] = anchor.item()
                    loss = loss + args.protect*anchor
                loss.backward()
                for group in groups:
                    group['lr'] = (args.lr if group is groups[0] else args.backbone_lr)*min(1.,step/5)
                for key,group in zip(('head_grad','backbone_grad'),groups):
                    row[key] = torch.nn.utils.clip_grad_norm_(group['params'],1.,error_if_nonfinite=True).item()
                opt.step()
                row.update(step=step,epoch=epoch,loss=loss.item(),beta_bc=u,beta_bi=v,
                           bc_loss=b.item(),bi_loss=c.item(),lr=[g['lr'] for g in groups],
                           seconds=time.monotonic()-t)
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
                if training_only and step==args.updates:
                    checkpoint(step)
                    (folder/'DONE').write_text(str(step))
                    return
                if step%args.interval==0 or i==len(batches):
                    checkpoint(step)
    (folder/'DONE').write_text(str(step))


def main():
    """训练或从增量导出完整模型，输出目录必须不存在。"""
    p = argparse.ArgumentParser()
    p.add_argument('--export',type=Path)
    p.add_argument('--out',required=True)
    for key in ('root','prior','model','index'):
        p.add_argument('--'+key)
    p.add_argument('--method',choices=['S1','G4','G4bal','W4bal'],default='S1')
    for key,val in dict(steps=80,extra=0,dev=20,depth=0,epochs=1,interval=20,seed=42,
                        threshold=.8,lr=.0001,backbone_lr=1e-6).items():
        p.add_argument('--'+key,type=type(val),default=val)
    a = p.parse_args()
    if a.export:
        model = restore(a.export)
        dest = Path(a.out)
        dest.mkdir(parents=True,exist_ok=False)
        model.save_pretrained(dest)
        base = Path(json.loads((a.export.parent/'config.json').read_text())['model'])
        if (base/'tokenizer_config.json').exists():
            from transformers import AutoTokenizer
            AutoTokenizer.from_pretrained(base,local_files_only=True).save_pretrained(dest)
        return
    if not all((a.root,a.prior,a.model)) or min(a.steps,a.dev,a.epochs,a.interval,a.lr,a.backbone_lr)<=0:
        p.error('需要训练路径、正数配额、轮数、评测间隔和学习率')
    if not 0<a.threshold<1 or a.extra<0 or bool(a.extra)!=bool(a.index):
        p.error('阈值应在 (0,1)，追加数据必须同时指定 extra 和 index')
    run(a)


if __name__=='__main__':
    main()
