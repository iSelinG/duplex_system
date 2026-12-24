"""计算离散事件奖励，输出各分项、判定结果与参与策略损失的动作位置。"""
from bisect import bisect_left
from .events import ID, N, C, I, BC


def score(e, actions, semantic_weight=1., time_weight=1., recognition_only=False):
    """给一条已采样轨迹打分。只使用标注确定评分范围，不改变模型的动作。"""
    if len(actions) < e.stop:
        raise ValueError("incomplete rollout")
    w, k, a = e.window, e.kind, e.anchor
    target = C if k in ("C","I") else N
    hits = [b for b in w if actions[b] == target]
    p = hits[0] if hits else None
    mask = {b for b in w if p is None or b <= p}
    delta = None
    S = L = 0.
    details = {}
    # 完句只认首次接话。录音过短时用边界监督，避免将未观察到的未来当成漏接。
    if k == "C":
        if p is not None:
            delta = e.times[p]-e.gold_ms if e.times else 160*(p-a)
        if e.short:
            early = p is not None and delta < -150
            outcome, E = ("early",-2) if early else ("short",0)
            if not early:
                mask.add(a)
                S = (1 if actions[a] == C else -.3 if actions[a] == N else -.5)
        elif p is None:
            outcome,E = "missing",-2
        elif delta < -150:
            outcome,E = "early",-3
        elif delta <= 600:
            outcome,E = "timely",1
            L = .5 if delta < 0 else (1,.8,.5,.2)[bisect_left((160,320,480),delta)]
        else:
            outcome,E = ("aux",0) if delta <= 800 else ("late",-1)
    # 未完句在全段检查抢话，停顿内的错误更重。语义项仅看可信边界。
    elif k == "I":
        outcome,E = ("safe",1) if p is None else ("pause",-3) if p in e.pause else ("speech",-2)
        if a >= 0:
            mask.add(a)
            S = .5*(actions[a] == I) - .3*(actions[a] == BC)
    # 附和时任一 N 都算误打断。q 是识别比例，u 是 N 占比，c 表示错误接话。
    elif k == "BC":
        mask.update(w)
        mask.update(e.semantic)
        outcome,E = ("safe",1) if not hits else ("interrupt",-3)
        v = [actions[b] for b in e.semantic]
        q,u,c = v.count(BC)/len(v), v.count(N)/len(v), int(C in v)
        S = q if recognition_only else q - .5*u - 2*c
        details = dict(recognition=q, nonidle=u, takeover=c, idle=v.count(ID)/len(v), hits=hits)
    # 插话先取首个 N 再判时间。块级代理没有毫秒精度，禁用速度分。
    elif k == "BI":
        mask.update(e.semantic)
        if e.times and p is not None:
            delta = e.times[p]-e.gold_ms
        success = p is not None and (not e.times or delta >= 50)
        outcome,E = ("hit",1) if success else ("miss",-3)
        if success and e.times:
            L = (1,.8,.6,.3,0,-.5)[bisect_left((120,160,200,320,400),delta)]
        S = -sum(actions[b] == BC for b in e.semantic)/len(e.semantic)
    else:
        raise ValueError(k)
    # 保留未加权的 E、S、L，便于从 trace 复算总分。
    return dict(kind=k, mode=e.mode, short=e.short, first=p, delta=delta, outcome=outcome,
                E=E, S=S, L=L, reward=E+semantic_weight*S+time_weight*L,
                positions=sorted(mask), **details)
