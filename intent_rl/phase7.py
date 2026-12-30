"""第七阶段：冻结主干、嵌套小样本、等步数比较和独立策略校准。"""
import argparse
import json
import math
import random
from pathlib import Path

import torch

from .cohorts import choose
from .features import extract, load_model
from .evaluation7 import calibrate_policies, evaluate_run, stability, sweep
from .trainer7 import fit
from .phase6 import write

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
    group = p.add_mutually_exclusive_group()
    group.add_argument('--train-only',action='store_true')
    group.add_argument('--evaluate-run',type=Path)
    a = p.parse_args()
    if a.calibration and (a.train_only or a.evaluate_run):
        p.error('校准、训练和重评不能同时指定')
    if a.evaluate_run:
        previous = json.loads((a.evaluate_run/'config.json').read_text())
        if Path(previous['model']).resolve()!=Path(a.model).resolve():
            p.error('重评基座与训练基座不一致')
        for key in ('steps','dev','updates','seed','sizes','methods'):
            setattr(a,key,previous[key])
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
        calibrate_policies(model,prior,folder,a)
        return
    events = [e for e,_ in prior]
    if a.evaluate_run:
        if events != json.loads((a.evaluate_run/'prior.json').read_text()):
            p.error('重评事件与训练清单不一致')
        dev = extract(model,[pair for pair in prior if pair[0]['part']=='dev'],expert=True)
        evaluate_run(model,dev,a.evaluate_run,folder,a)
        (folder/'DONE').write_text('重评完成')
        return
    write(folder/'prior.json',events)
    # 纯训练不提取开发集特征，也不需要长历史回放。
    inputs = [pair for pair in prior if pair[0]['part']=='train'] if a.train_only else prior
    bank = extract(model,inputs,expert=True,lengths=(5,) if a.train_only else (5,40))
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
        write(folder/f'events-{size}.json',[x['event'] for x in batch]+[e for e in events if e['part']=='dev'])
        for method in a.methods:
            fit(model,batch,size//4,method,a)
    if not a.train_only:
        evaluate_run(model,dev,folder,folder,a)
    (folder/'DONE').write_text('检查各组 SKIPPED 及评测状态')


if __name__=='__main__':
    main()
