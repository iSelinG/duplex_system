"""四场景分层采样。配额按整次实验计算，同一基线和增强组只替换部分完句。"""
import hashlib
import json
import random


SCENES = ("complete", "incomplete", "backchannel", "barge-in")
RL = {f"R{i}-V{v}": .01 for i in (1, 2) for v in (1, 2)}
PAIRED = ("R-PAIR", "R-FIRST", "R-PROJ", "R-WL")
RL.update({name: .01 for name in PAIRED})
EXPERIMENTS = ("S0", "S1", *RL)


def rows(data):
    """顺序读取原文件，只以音频哈希排重，拒绝缺少身份信息的行。"""
    with data.path.open("rb") as f:
        for off, line in zip(data.rows, f):
            row = json.loads(line)
            if not row.get("audio_sha256") or not row.get("id"):
                raise ValueError("pilot requires audio_sha256 and id")
            yield off, row


def quotas(counts, size, enhanced):
    """最大余数法分配原始配额，增强组只从 complete 挪给 BC。"""
    total = sum(counts.values())
    if size > total or any(not counts.get(k) for k in SCENES):
        raise ValueError("训练集不足或缺少场景，请检查 manifest")
    q = {k: counts[k]*size//total for k in SCENES}
    order = sorted(SCENES, key=lambda k: -(counts[k]*size % total))
    for k in order[:size-sum(q.values())]:
        q[k] += 1
    if enhanced:
        extra = round(size*.2) - q["backchannel"]
        if extra < 0 or extra > q["complete"]:
            raise ValueError("BC 目标20%与原始分布不兼容")
        q["complete"] -= extra
        q["backchannel"] += extra
    return q


def build(data, val, args):
    """建立整次无放回采样表，所有实验排除相同的 RL 候选，验证音频优先剔除。"""
    seed, size = args.seed, args.rounds*args.ce_batch
    seen = {r["audio_sha256"] for _, r in rows(val)}
    first = {k//1024:k for k in reversed(data.pool["BC"])}
    pools = {k:[] for k in SCENES}
    removed = 0
    digest = hashlib.sha256()
    for off, row in rows(data):
        sha = row["audio_sha256"]
        if sha in seen:
            removed += 1
            continue
        seen.add(sha)
        found = data.db.execute("SELECT body FROM meta WHERE id=?", (row["id"],)).fetchone()
        meta = json.loads(found[0]) if found else row
        scene = (meta.get("screening") or {}).get("state")
        if scene not in pools:
            raise ValueError(f"missing/unknown screening.state: {row['id']}")
        pools[scene].append(off)
        digest.update(json.dumps([row["id"],sha,scene,off]).encode())
    counts = {k:len(v) for k,v in pools.items()}
    q = quotas(counts,size,args.pilot in ("S1","R2-V1","R2-V2"))
    for scene, offsets in pools.items():
        random.Random(f"{seed}:{scene}").shuffle(offsets)
    bc = pools["backchannel"]
    eligible = [off for off in bc if off in first]
    random.Random(f"{seed}:rl").shuffle(eligible)
    limit = min(500, max(0,len(bc)-max(round(size*.2),quotas(counts,size,False)["backchannel"])))
    reserve = set(eligible[:limit])
    events = [first[o] for o in eligible[:limit]]
    need = 4*(args.rounds//args.rl_interval) if args.pilot in RL else 0
    if need > len(events) or (args.pilot in RL and not need):
        raise ValueError("BC有效事件不足或没有安排RL更新")
    pools["backchannel"] = [off for off in bc if off not in reserve]
    # 保持其他场景的槽位一致，增强组在原始完句末尾槽位替换 BC。
    base = quotas(counts,size,False)
    offsets = []
    for k in SCENES:
        if q[k] > len(pools[k]):
            raise ValueError(f"{k} insufficient after reserving BC pool")
        offsets.extend(pools[k][:min(q[k],base[k])])
        if k == "complete":
            offsets.extend(pools["backchannel"][base["backchannel"]:q["backchannel"]])
    random.Random(f"{seed}:ce").shuffle(offsets)
    if len(set(offsets)) != size:
        raise ValueError("CE sampling conflict")
    if args.pilot in PAIRED:
        # 从已经去重的插话池中排除本轮全部 CE，同一剪辑只取第一个事件。
        bi = {k//1024:k for k in reversed(data.pool["BI"])}
        used = set(offsets)
        candidates = [bi[o] for o in pools["barge-in"] if o in bi and o not in used]
        random.Random(f"{seed}:bi").shuffle(candidates)
        if len(candidates) < need//2:
            raise ValueError("独立 BI 事件不足，检查 manifest 与过滤条件")
        events = [key for i in range(0, need//2, 2)
                  for key in events[i:i+2] + candidates[i:i+2]]
    info = dict(available=counts, excluded=removed, ce_counts=q, reserved=len(reserve),
                rl_events=need, index_digest=digest.hexdigest(),
                order_digest=hashlib.sha256(json.dumps([offsets,events[:need]]).encode()).hexdigest())
    return offsets,events,info


def schedule(offsets,events,args,step):
    """第 step 步使用固定 CE 切片，每隔指定步数额外取四个不同的 BC 事件。"""
    end = step*args.ce_batch
    keys = []
    if args.pilot in RL and step % args.rl_interval == 0:
        j = 4*(step//args.rl_interval)
        keys = events[j-4:j]
    return offsets[end-args.ce_batch:end],keys


def ce_batch(data, offsets):
    """按偏移读取监督行，拼批前保留真实历史，逐条检查标签。"""
    from .data import encode
    batch = []
    for off in offsets:
        data.file.seek(off)
        row = json.loads(data.file.readline())
        ids,y = encode(row,data.layout,data.max_length)
        batch.append((row["id"],ids,y))
    return batch


def micro_loss(model, rows, blocks, device):
    """右侧填充，只有状态位置参与损失。复用 refactor 原始单次移位与全步分母。"""
    import torch
    from soulx_swift.loss import state_loss
    width = max(len(ids) for _,ids,_ in rows)
    inputs = torch.zeros((len(rows),width),dtype=torch.long)
    labels = torch.full_like(inputs,-100)
    mask = torch.zeros_like(inputs)
    for i,(_,ids,y) in enumerate(rows):
        inputs[i,:len(ids)] = torch.tensor(ids)
        labels[i,4:len(ids):3] = torch.tensor(y)
        mask[i,:len(ids)] = 1
    logits = model(input_ids=inputs.to(device),attention_mask=mask.to(device),use_cache=False).logits
    return state_loss(logits.float(),labels.to(device),{},blocks)
