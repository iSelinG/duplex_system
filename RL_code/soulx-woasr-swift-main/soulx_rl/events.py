"""提取评分事件。块号从 0 开始，window 保存参与事件判定的块号。"""
from dataclasses import dataclass
from math import isfinite
from soulx_swift.block_clock import block_availability_ms

ID, N, C, I, BC = range(5)
KINDS = ("C", "I", "BC", "BI")
UNCERTAIN = {"fallback_short_untranscribed", "fallback_semantic_uncertain_wait",
             "fallback_semantic_uncertain_speech"}


@dataclass(frozen=True)
class Event:
    """一条训练事件。anchor 是标注边界，semantic 是语义计分块，pause 是停顿块。"""
    kind: str
    window: tuple
    anchor: int
    semantic: tuple = ()
    pause: tuple = ()
    times: tuple = ()
    gold_ms: float = 0
    end_ms: float = 0
    short: bool = False

    @property
    def stop(self):
        """给出采样右边界（不含），覆盖事件检测和语义打分所需的最后一块。"""
        return 1 + max((*self.window, *self.semantic, self.anchor))

    @property
    def mode(self):
        """标记真实毫秒时间或标签块代理，避免把代理时延与线上决策时间混在一起。"""
        return "ms" if self.times else "block_proxy"


def runs(y, label):
    """依次找出指定类别的连续段，返回左闭右开的起止块号。"""
    i = 0
    while i < len(y):
        if y[i] != label:
            i += 1
            continue
        j = i + 1
        while j < len(y) and y[j] == label:
            j += 1
        yield i, j
        i = j


def extract(y, meta):
    """优先使用显式事件时间。缺少时根据五态标签恢复候选区间，插话还需要片段来源确认。

    可选上游字段，以剪辑起点为零点，单位毫秒。
    duration_ms 表示时长，decision_ms、label_sources 均按块对齐。
    rl_events: [{"kind":"C", "start_ms":0, "gold_ms":1600,"end_ms":2600,"anchor":9}].
    start_ms 和 end_ms 限定搜索范围，C 和 BI 分别以完句、插话起点作为 gold_ms。
    I 可提供 pause_ms、resume_ms 和锚点块号 anchor。BC 与 BI 可用 gold_blocks
    指定独立于决策时间的语义评分块。没有 rl_events 时从已有五态与片段标签推导。
    """
    n = len(y)
    sources = meta.get("label_sources") or [None] * n
    if len(sources) != n:
        raise ValueError("label_sources length mismatch")
    trusted = lambda b: sources[b] not in UNCERTAIN
    first_i = y.index(I) if I in y else -1
    state = (meta.get("screening") or {}).get("state")
    if "rl_events" in meta:
        duration = meta["duration_ms"]
        times = tuple(meta.get("decision_ms") or block_availability_ms(n, duration))
        if (len(times) != n or not all(isfinite(t) and 0 <= t <= duration for t in times)
                or sorted(times) != list(times)):
            raise ValueError("invalid clip-relative decision_ms")
        for spec in meta["rl_events"]:
            k = spec["kind"]
            start, end = spec["start_ms"], spec["end_ms"]
            gold = spec.get("gold_ms", start)
            if k not in KINDS or not 0 <= start <= gold <= end <= duration:
                raise ValueError("invalid event boundaries")
            if k in ("C", "BI") and "gold_ms" not in spec:
                raise ValueError("C and BI need gold_ms")
            window = tuple(b for b,t in enumerate(times) if start <= t <= end)
            if not window:
                continue
            anchor = spec.get("anchor", -1)
            pause = semantic = ()
            short = False
            if k == "C":
                short = end < gold + 800
                if short and anchor == -1:
                    continue
                if not any(gold-150 <= times[b] <= gold+600 for b in window):
                    continue
            if k == "I" and "pause_ms" in spec:
                a, r = spec["pause_ms"], spec["resume_ms"]
                if not start <= a < r <= end:
                    raise ValueError("invalid pause interval")
                pause = tuple(b for b in window if a <= times[b] < r)
            if k in ("BC","BI"):
                if k == "BI" and not any(times[b] >= gold+50 for b in window):
                    continue
                label = BC if k == "BC" else N
                pool = spec.get("gold_blocks", [b for b in window if times[b] >= gold])
                semantic = tuple(sorted({b for b in pool if 0 <= b < n and y[b] == label and trusted(b)}))
                if not semantic:
                    continue
            if anchor != -1 and (not 0 <= anchor < n or not trusted(anchor)):
                continue
            if k in ("C","I") and anchor >= 0 and y[anchor] != (C if k == "C" else I):
                raise ValueError("anchor class mismatch")
            yield Event(k, window, anchor, semantic, pause, times, gold, end, short)
        return

    if state == "barge-in":
        for a,j in runs(y,N):
            if trusted(a):
                blocks = tuple(range(a,j))
                yield Event("BI", blocks, a, blocks)
            break
    for a,j in runs(y,BC):
        if all(map(trusted, range(a,j))):
            blocks = tuple(range(a,j))
            yield Event("BC", blocks, a, blocks)
    last = 0
    for a,j in runs(y,C):
        start = next((b for b in range(last,a) if y[b] == N and trusted(b)), None)
        last = j
        if start is None or not trusted(a):
            continue
        stop = next((b for b in range(j,n) if y[b] in (N,BC,C)), n)
        yield Event("C", tuple(range(start,stop)), a, short=stop-a <= 5)
    for a,j in runs(y,I):
        if not trusted(a) or a == 0 or y[a-1] != N:
            continue
        start = a-1
        while start and y[start-1] == N:
            start -= 1
        while j < n and y[j] in (I,ID):
            j += 1
        if j < n and y[j] != N:
            continue
        if state == "incomplete" and C not in y and a == first_i:
            start, stop = y.index(N), n
        else:
            stop = j
        yield Event("I", tuple(range(start,stop)), a, pause=tuple(range(a,j)))
