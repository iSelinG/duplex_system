"""原样复用第四阶段事件。可选同来源、不重叠的新录音作为第二阶段。"""
import json
import random
from collections import Counter
from pathlib import Path
from .events import FILES,split


def choose(args):
    """同一个 recording_id 在两个训练阶段和开发集之间互斥。"""
    pools = {}
    owners = {}
    used = set()
    with open(args.prior) as f:
        for line in f:
            e = json.loads(line)
            src,row,kind,sid,part = (e[k] for k in ('src','row','kind','recording_id','part'))
            if part not in ('train','dev') or src not in (0,1) or kind not in ('BC','BI'):
                raise ValueError('原事件来源、类型或划分错误')
            if not sid or owners.setdefault(sid,part)!=part or (src,row) in used:
                raise ValueError('原清单含重复行或跨集合录音')
            used.add((src,row))
            pools.setdefault((part,src,kind),[]).append(e)
    if args.index:
        with open(args.index) as f:
            for line in f:
                e = json.loads(line)
                sid = e['recording_id']
                if sid in owners or split(sid)!='train' or e['start']<40:
                    continue
                if e['agent_speaking'] is True and e['continuous'] is True:
                    pools.setdefault(('next',e['src'],e['kind']),[]).append(dict(e,part='next'))
    rng = random.Random(42)
    chosen = {}
    parts = [('train',args.steps),('dev',args.dev)]
    if args.index:
        parts.append(('next',getattr(args,'extra',args.steps)))
    for part,n in parts:
        if not n:
            continue
        for src in (0,1):
            for kind in ('BC','BI'):
                pool = pools.get((part,src,kind),[])
                if part=='next':
                    rng.shuffle(pool)
                taken = 0
                for e in pool:
                    uid = (src,e['row'])
                    if uid in chosen or (part=='next' and uid in used):
                        continue
                    if (e['agent_speaking'] is not True or e['continuous'] is not True
                            or not 40<=e['start']<e['end'] or not e['recording_id']):
                        raise ValueError(f'证据缺失或窗口错误 {uid}')
                    chosen[uid] = e
                    taken += 1
                    if taken==n:
                        break
                if taken!=n:
                    raise ValueError(f'{part}/{src}/{kind} 仅 {taken}，需要 {n}')
    print('事件配额',Counter((e['part'],e['src'],e['kind']) for e in chosen.values()))
    seen = set()
    for src,name in enumerate(FILES):
        with (Path(args.root)/name).open() as f:
            for row,line in enumerate(f):
                e = chosen.pop((src,row),None)
                if e is None:
                    continue
                obj = json.loads(line)
                sha = obj.get('audio_sha256')
                if sha and sha in seen:
                    raise ValueError('重复音频 SHA')
                if sha:
                    seen.add(sha)
                if e.get('packed_id') and obj.get('id') and e['packed_id']!=obj['id']:
                    raise ValueError('packed_id 与原始文件不符')
                yield e,obj
    if chosen:
        raise ValueError('索引指向不存在的行')
