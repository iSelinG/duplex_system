"""仅索引两个 P0 文件。没有可靠的播放与角色标注时禁止自动猜测 BI。"""
import hashlib
import json
import random
from pathlib import Path

FILES = ('smoothconv_expert_v1/packed/soulx_sc_expert_v1.jsonl',
         'duplexconv_expert_pilot_edu/packed/soulx_dp_expert_edu_v1.jsonl')


def split(key):
    """同一原始录音的所有事件固定在同一个集合。"""
    bucket = int(hashlib.sha256(('42:'+key).encode()).hexdigest(), 16) % 10
    return 'test' if bucket == 0 else 'dev' if bucket == 1 else 'train'


def scan(root):
    """只列字段和行数，不在日志中打印原始语音、文本。"""
    for src, name in enumerate(FILES):
        fields = set()
        count = 0
        with (Path(root)/name).open() as f:
            for line in f:
                fields.update(json.loads(line))
                count += 1
        print(src, name, count, sorted(fields), flush=True)


def select(root, index, steps, dev, seed):
    """索引使用从零开始的行和块号，半开区间。两来源、两类严格等额。"""
    if steps <= 0 or dev < 1:
        raise ValueError('steps 必须是正整数，dev 每来源每类至少 1')
    pool = {}
    owners = {}
    with open(index) as f:
        for line in f:
            e = json.loads(line)
            src, row, begin, end = (e[k] for k in ('src','row','start','end'))
            if any(type(i) is not int for i in (src,row,begin,end)) or src not in (0,1) or row < 0:
                raise ValueError('非法来源或行号')
            if e['kind'] not in ('BC','BI') or not 0 <= begin < end:
                raise ValueError('非法事件')
            sid = e['recording_id']
            if not isinstance(sid, str) or not sid.strip() or owners.setdefault((src,row),sid) != sid:
                raise ValueError('需要一致的原录音 ID')
            if begin < 40 or e['agent_speaking'] is not True or e['continuous'] is not True:
                continue
            pool.setdefault((split(sid),src,e['kind']),[]).append(e)
    print('合格池', {str(k):len(v) for k,v in pool.items()}, flush=True)
    rng = random.Random(seed)
    chosen = []
    used = set()
    # 优先处理稀缺桶，同一行只抽一个事件。
    quotas = {(part,src,k):n for part,n in [('train',steps),('dev',dev)]
              for src in range(2) for k in ('BC','BI')}
    for key in sorted(quotas,key=lambda k: len(pool.get(k,[]))):
        candidates = pool.get(key,[])
        rng.shuffle(candidates)
        taken = 0
        for e in candidates:
            uid = (e['src'],e['row'])
            if uid in used:
                continue
            used.add(uid)
            chosen.append(dict(e,part=key[0]))
            taken += 1
            if taken == quotas[key]:
                break
        if taken < quotas[key]:
            raise ValueError(f'{key} 仅 {taken} 条，需 {quotas[key]}，请减少步数或补齐标注')
    by_row = {(e['src'],e['row']):e for e in chosen}
    seen = set()
    for src,name in enumerate(FILES):
        with (Path(root)/name).open() as f:
            for row,line in enumerate(f):
                e = by_row.pop((src,row),None)
                if e is None:
                    continue
                obj = json.loads(line)
                sha = obj.get('audio_sha256')
                if sha and sha in seen:
                    raise ValueError('重复 audio_sha256，请先去重')
                seen.add(sha)
                yield e,obj
    if by_row:
        raise ValueError('标注行超出文件范围')


def build(root,dest):
    """兼容已标注的连续对话。只读明确的角色和事件字段，缺失时由服务器适配。"""
    count = 0
    with open(dest,'x') as out:
        for src,name in enumerate(FILES):
            with (Path(root)/name).open() as f:
                for row,line in enumerate(f):
                    obj = json.loads(line)
                    if obj.get('continuous') is not True or not obj.get('recording_id'):
                        continue
                    for event in obj.get('events') or []:
                        if not isinstance(event,dict) or event.get('agent_speaking') is not True:
                            continue
                        kind = {'backchannel':'BC','barge-in':'BI','BC':'BC','BI':'BI'}.get(event.get('kind'))
                        if kind and 'start_block' in event and 'end_block_exclusive' in event:
                            e = dict(src=src,row=row,recording_id=obj['recording_id'],
                                     continuous=True,agent_speaking=True,kind=kind,
                                     start=event['start_block'],end=event['end_block_exclusive'])
                            if 'onset_ms' in event:
                                e['onset_ms'] = event['onset_ms']
                            print(json.dumps(e),file=out)
                            count += 1
    if not count:
        raise ValueError('没有匹配的显式对话事件。请按文档对齐上游标注，禁止用 N 代替 BI。')
    print('写出事件数',count)
