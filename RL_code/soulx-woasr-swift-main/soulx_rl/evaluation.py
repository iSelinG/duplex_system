import json
from collections import Counter,defaultdict
from statistics import mean
from .reward import score
from .policy import rollout


def summarize(rows):
    """按单个场景和时钟汇总成功率，完句分别统计 600 与 800 毫秒窗口。"""
    count = Counter(r["outcome"] for r in rows)
    n = len(rows)
    k = rows[0]["kind"]
    out = dict(n=n,counts=dict(count))
    if k == "C" and not rows[0]["short"]:
        for limit,good in [(600,("timely",)),(800,("timely","aux"))]:
            delays = [r["delta"] for r in rows if r["outcome"] in good]
            out[str(limit)] = dict(early=count["early"]/n,timely=len(delays)/n,
                                   miss=(n-count["early"]-len(delays))/n,**latency(delays))
    if k == "I":
        out["interrupt"] = 1-count["safe"]/n
    if k == "BC":
        out.update(interrupt=count["interrupt"]/n,recognition=mean(r["recognition"] for r in rows),
                   idle=mean(r["idle"] for r in rows))
    if k == "BI":
        out.update(success=count["hit"]/n,
                   **latency([r["delta"] for r in rows if r["outcome"]=="hit" and r["delta"] is not None]))
    return out


def latency(values):
    """仅对成功样本计算均值与线性插值分位数，无命中时只报计数。"""
    v = sorted(values)
    if not v:
        return {"hits_with_time":0}
    out = dict(hits_with_time=len(v),mean=mean(v))
    for p in (50,90,99):
        x = (len(v)-1)*p/100
        j = int(x)
        out[f"p{p}"] = v[j]+(v[min(j+1,len(v)-1)]-v[j])*(x-j)
    return out


def evaluate(model,data,path):
    """用贪心闭环推理评测模型，逐事件落盘并按场景、时钟和截断标志分组。"""
    groups = defaultdict(list)
    with path.open("w") as f:
        for pool in data.pool.values():
            for key in pool:
                name,ids,e = data.get(key)
                actions,_ = rollout(model,ids,e.stop,data.layout,greedy=True)
                r = score(e,actions)
                r.pop("positions")
                r.update(id=name,event=key%1024,actions=actions,anchor=e.anchor,
                         window=[e.window[0],e.window[-1]],gold_ms=e.gold_ms if e.times else None)
                f.write(json.dumps(r)+"\n")
                groups[f"{e.kind}/{e.mode}"+("/short" if e.short else "")].append(r)
    return {k:summarize(v) for k,v in groups.items()}
