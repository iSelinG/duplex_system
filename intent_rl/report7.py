"""汇总第七阶段局部结果。使用相同种子、数据量、步数和历史的纯监督为对照。"""
import csv
import json
import sys
from pathlib import Path
from statistics import mean,median


def paired(path,ref):
    """按来源、录音、行与事件范围配对，避免漏检造成的时延偏差。"""
    def read(p):
        data = json.loads(p.read_text())
        out = {tuple(r['event'][k] for k in ('src','recording_id','row','start','end')):r['delay_ms']
               for r in data if r['event']['kind']=='BI'}
        if len(out)!=sum(r['event']['kind']=='BI' for r in data):
            raise ValueError('插话事件重复')
        return out
    a,b = read(path),read(ref)
    if a.keys()!=b.keys():
        raise ValueError('事件集合不一致')
    diffs = [a[k]-b[k] for k in a if a[k] is not None and b[k] is not None]
    return len(diffs),mean(diffs) if diffs else None,median(diffs) if diffs else None


def collect(root):
    """输出固定单块门控下的全部检查点；匹配策略结果另存 matched.jsonl。"""
    seed = json.loads((root/'config.json').read_text())['seed']
    def records(folder):
        return {(r['step'],r['blocks']):r for r in
                map(json.loads,(folder/'summary.jsonl').read_text().splitlines())}
    for path in sorted(root.glob('*/trend.json')):
        folder = path.parent
        method,size = folder.name.split('-')
        control = root/('S1-'+size)
        reference = records(control)
        trends = json.loads(path.read_text())
        for (step,h),r in records(folder).items():
            b = reference[step,h]
            name = f'dev-{step}-h{h}.json'
            n,d,m = paired(folder/name,control/name)
            p,q = r.pop('latency_ms') or (None,None)
            u,v = b['latency_ms'] or (None,None)
            yield dict(seed=seed,method=method,size=size,epoch=4*step/int(size),**r,
                       p50=p,p90=q,paired_n=n,paired_mean_delta_ms=d,paired_median_delta_ms=m,
                       safe_delta_pp=100*(r['bc_safe']-b['bc_safe']),
                       success600_delta_pp=100*(r['success_600ms']-b['success_600ms']),
                       p50_delta_ms=p-u if None not in (p,u) else None,
                       p90_delta_ms=q-v if None not in (q,v) else None,
                       trend=trends[str(h)].get(str(step),''))


if __name__=='__main__':
    writer = None
    for folder in sys.argv[1:]:
        for row in collect(Path(folder)):
            if writer is None:
                writer = csv.DictWriter(sys.stdout,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    if writer is None:
        raise SystemExit('未找到完整训练结果')
