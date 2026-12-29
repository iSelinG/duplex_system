"""锁定候选以后才运行。按第四阶段分桶在未用于选型的录音上做配对复测。"""
import argparse
import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace
import torch
from .events import split
from .features import extract,load_model
from .cohorts import choose
from .phase5 import assess


def main():
    """只读取指定权重，对同一份留出事件清单评估长短历史。"""
    p = argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--index',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--per-cell',type=int,default=50)
    p.add_argument('--heads',nargs='+',required=True,help='如 B4/0 S1/80 W4/80')
    cli = p.parse_args()
    args = SimpleNamespace(**json.loads((cli.run/'config.json').read_text()))
    if cli.per_cell < 1:
        raise ValueError('每组至少一条')
    ids = set()
    hashes = set()
    excluded = set()
    for line in (cli.run/'events.jsonl').read_text().splitlines():
        e = json.loads(line)
        hashes.add(e['window_sha256'])
        if e.get('audio_sha256'):
            hashes.add(e['audio_sha256'])
        ids.add(e['recording_id'])
        excluded.add((e['src'],e['row']))
    rng = random.Random(20261229)
    pool = []
    for line in Path(cli.index).open():
        e = json.loads(line)
        if (e['recording_id'] not in ids and split(e['recording_id'])=='test'
                and e['agent_speaking'] is True and e['continuous'] is True and e['start']>=40):
            pool.append(e)
    rng.shuffle(pool)
    cli.out.mkdir(parents=True,exist_ok=False)
    args.prior = cli.out/'holdout.jsonl'
    with args.prior.open('w') as f:
        for src in (0,1):
            for kind in ('BC','BI'):
                n = 0
                for e in pool:
                    key = (e['src'],e['row'])
                    if key in excluded or e['src']!=src or e['kind']!=kind or e['recording_id'] in ids:
                        continue
                    ids.add(e['recording_id'])
                    excluded.add(key)
                    print(json.dumps(dict(e,part='dev')),file=f)
                    n += 1
                    if n==cli.per_cell:
                        break
                if n!=cli.per_cell:
                    raise ValueError(f'留出录音不足 {src} {kind} {n}')
    args.index,args.dev,args.steps = None,cli.per_cell,0
    torch.set_num_threads(1)
    model = load_model(args.model)
    dev = extract(model,choose(args),expert=True)
    for x in dev:
        e = x['event']
        if e['window_sha256'] in hashes or e.get('audio_sha256') in hashes:
            raise ValueError('留出集与训练或开发集音频重叠')
    head = model.intent_head.cpu()
    with (cli.out/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames='method step blocks p50 p90 bc_safe bi_success bc_n bi_n mean_ms no_eligible seconds'.split())
        writer.writeheader()
        for spec in cli.heads:
            method,step = spec.split('/')
            if not method.isalnum() or not step.isdigit():
                raise ValueError(spec)
            folder = cli.out/method
            folder.mkdir(exist_ok=True)
            head.load_state_dict(torch.load(cli.run/method/f'head-{step}.pt',map_location='cpu',weights_only=True))
            assess(head,dev,folder,int(step),args,writer)


if __name__ == '__main__':
    main()
