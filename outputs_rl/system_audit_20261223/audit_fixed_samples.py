#!/usr/bin/env python3
"""Read-only fixed-sample diagnostics from existing dev-*.jsonl artifacts (no model forward, no GPU)."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/data/s00930307/2012_training/rl-training-20261222')
sys.path.insert(0, str(ROOT))
from soulx_swift.data import STATES
from soulx_rl.events import extract

VAL = Path('/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/val.jsonl')
MANIFEST = Path('/data/s00930307/vad_data_pipline/api_relabel/manifests/v3_api_ready.jsonl')
OUT = ROOT / 'outputs_rl/system_audit_20261223'
STATE_IDX = {s: i for i, s in enumerate(STATES)}
TOK_RE = re.compile(r'<\|user_([a-z]+)\|>')
MODELS = {
    'B0': ROOT/'outputs_rl/B0/baseline.jsonl',
    'J0': ROOT/'outputs_rl/J0/dev-100.jsonl',
    'J1': ROOT/'outputs_rl/J1/dev-100.jsonl',
    'C1': ROOT/'outputs_rl/C1/dev-100.jsonl',
    'D0': ROOT/'outputs_rl/D0/dev-100.jsonl',
    'D1': ROOT/'outputs_rl/D1/dev-100.jsonl',
    'S_backchannel': ROOT/'outputs_rl/S_backchannel/dev-20.jsonl',
    'S_barge_in': ROOT/'outputs_rl/S_barge_in/dev-20.jsonl',
}
KINDS = ('C', 'I', 'BC', 'BI')

def parse_states(content):
    return [STATE_IDX[m] for m in TOK_RE.findall(content)]

def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]

def is_good(kind, outcome):
    if kind == 'C':
        return outcome in ('timely', 'aux', 'short')
    if kind == 'I':
        return outcome == 'safe'
    if kind == 'BC':
        return outcome == 'safe'
    if kind == 'BI':
        return outcome == 'hit'
    return False

def conf_matrix(pairs):
    m = [[0]*5 for _ in range(5)]
    for g, p in pairs:
        m[g][p] += 1
    return m

def dist(preds):
    c = Counter(preds)
    n = sum(c.values())
    return {str(k): c.get(k, 0) for k in range(5)} | {'n': n}

def main():
    meta = {}
    for line in open(MANIFEST):
        r = json.loads(line)
        if r['id']:
            sc = r.get('screening') or {}
            meta[r['id']] = dict(source=sc.get('source'), language=r.get('language'), screening=sc)
    clips = {}
    event_index = {}
    for line in open(VAL):
        r = json.loads(line)
        cid = r['id']
        y = parse_states(r['messages'][0]['content'])
        events = list(extract(y, meta.get(cid, {})))
        clips[cid] = dict(y=y, source=meta.get(cid,{}).get('source'), language=meta.get(cid,{}).get('language'))
        for j, e in enumerate(events):
            event_index[(cid, j)] = e
            event_index[(e.kind, cid, j)] = e

    dev = {}
    for name, path in MODELS.items():
        if not path.exists():
            dev[name] = None; continue
        m = {}
        for r in rows(path):
            key = (r['kind'], r['id'], r['event'])
            m[key] = r
        dev[name] = m
        print(name, len(m))

    # sanity: same keys across models present
    base_keys = set(dev['B0'].keys())
    missing = {n: len(base_keys - set(m)) for n, m in dev.items() if m is not None and set(m) != base_keys}
    print('key set diffs:', missing)

    # Build unified per-event table
    per_event = []
    for key in sorted(base_keys, key=lambda k: (k[0], k[1], k[2])):
        kind, cid, j = key
        e = event_index.get(key)
        y = clips[cid]['y']
        entry = dict(kind=kind, id=cid, event=j, source=clips[cid]['source'], language=clips[cid]['language'],
                     gold=''.join(str(v) for v in y), anchor=e.anchor if e else None,
                     window=list(e.window) if e else None, semantic=list(e.semantic) if e else None,
                     pause=list(e.pause) if e else None, short=e.short if e else None, stop=e.stop if e else None,
                     models={})
        for name, m in dev.items():
            if m is None: continue
            r = m[key]
            entry['models'][name] = dict(outcome=r['outcome'], reward=r['reward'], first=r['first'],
                                         actions=''.join(str(a) for a in r['actions']),
                                         E=r.get('E'), S=r.get('S'), L=r.get('L'))
        per_event.append(entry)
    with open(OUT / 'per_event_predictions.jsonl', 'w') as f:
        for e in per_event:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')

    # 1) Pairwise transitions
    pairs = [('B0','J1'), ('B0','C1'), ('C1','D1'), ('C1','D0'), ('B0','D1')]
    transitions = {}
    for a, b in pairs:
        if dev[a] is None or dev[b] is None: continue
        out = {}
        for kind in KINDS:
            keys = [k for k in base_keys if k[0] == kind]
            oc = Counter((dev[a][k]['outcome'], dev[b][k]['outcome']) for k in keys)
            good = Counter()
            for k in keys:
                ga = is_good(kind, dev[a][k]['outcome']); gb = is_good(kind, dev[b][k]['outcome'])
                good[f'{int(ga)}->{int(gb)}'] += 1
            rewards = [dev[b][k]['reward'] - dev[a][k]['reward'] for k in keys]
            out[kind] = dict(n=len(keys), outcome_transitions={f'{x}->{y}': v for (x,y), v in sorted(oc.items())},
                             good_transitions=dict(good),
                             improved=sum(d>1e-9 for d in rewards), worsened=sum(d<-1e-9 for d in rewards),
                             same=sum(abs(d)<=1e-9 for d in rewards),
                             reward_delta_mean=round(sum(rewards)/len(rewards), 4) if rewards else None)
        transitions[f'{a}->{b}'] = out

    # 2) Confusion / key-region distributions / position stats / consistency
    model_kinds = {}
    for name, m in dev.items():
        if m is None: continue
        mk = {}
        for kind in KINDS:
            keys = [k for k in base_keys if k[0] == kind]
            key_pairs = []; all_pairs = []; event_means = []
            pos = defaultdict(lambda: [Counter(), 0])  # 'first','second','later'
            repeat_total = repeat_same = adj_total = 0
            anchor_pred = Counter(); tail_pred = Counter(); anchor_n = tail_n = 0
            for k in keys:
                e = event_index.get(k); y = clips[k[1]]['y']; r = m[k]; actions = r['actions']
                region = e.semantic if kind in ('BC','BI') else e.window
                region_idx = [b for b in region if b < len(actions)]
                if kind == 'C' and len(region_idx):
                    # include anchor and tail within actions
                    a = e.anchor
                    if a < len(actions):
                        anchor_pred[actions[a]] += 1; anchor_n += 1
                    for b in range(a+1, min(len(actions), e.stop)):
                        tail_pred[actions[b]] += 1; tail_n += 1
                pairs_ev = [(y[b], actions[b]) for b in region_idx if b < len(y)]
                key_pairs.extend(pairs_ev); event_means.append(sum(int(g==p) for g,p in pairs_ev)/max(1,len(pairs_ev)))
                all_idx = [b for b in range(min(len(actions), len(y)))]
                all_pairs.extend((y[b], actions[b]) for b in all_idx)
                # position stats over semantic (BC/BI)
                if kind in ('BC','BI'):
                    sem = [b for b in e.semantic if b < len(actions)]
                    for ii, b in enumerate(sem):
                        bucket = 'first' if ii == 0 else 'second' if ii == 1 else 'later'
                        pos[bucket][0][actions[b]] += 1; pos[bucket][1] += 1
                # repeat consistency in key region
                for b1, b2 in zip(region_idx, region_idx[1:]):
                    adj_total += 1; repeat_same += int(actions[b1] == actions[b2])
            # per-event macro predicted class fractions (not needed; event_means accuracy)
            mk[kind] = dict(
                n=len(keys),
                key_region=('semantic' if kind in ('BC','BI') else 'window'),
                confusion_true_by_pred_key=conf_matrix(key_pairs),
                key_region_accuracy_micro=round(sum(g==p for g,p in key_pairs)/max(1,len(key_pairs)), 6),
                key_region_accuracy_macro_per_event=round(sum(event_means)/max(1,len(event_means)), 6),
                all_block_confusion_true_by_pred=conf_matrix(all_pairs),
                pred_distribution_key=dist([p for g,p in key_pairs]),
                gold_distribution_key=dist([g for g,p in key_pairs]),
                semantic_position_pred=({b: dict(distribution=v[0], n=v[1]) for b,v in pos.items()} if kind in ('BC','BI') else None),
                adjacent_same_state_rate_key_region=round(repeat_same/max(1,adj_total), 6),
                complete_anchor_pred=dict(distribution=dist_tmp(anchor_pred), n=anchor_n) if kind == 'C' else None,
                complete_tail_pred=dict(distribution=dist_tmp(tail_pred), n=tail_n) if kind == 'C' else None,
            )
        model_kinds[name] = mk

    # 3) cause categorization for B0 good -> RL bad (BC/BI), and representative samples
    causes = {}
    reps = {}
    for new in ['J1','C1','D1']:
        if dev.get(new) is None: continue
        for kind in ('BC','BI'):
            keys = [k for k in base_keys if k[0]==kind]
            bad = [k for k in keys if is_good(kind, dev['B0'][k]['outcome']) and not is_good(kind, dev[new][k]['outcome'])]
            c = Counter()
            for k in bad:
                e = event_index[k]; actions = dev[new][k]['actions']
                sem = [actions[b] for b in e.semantic if b < len(actions)]
                if kind == 'BI':
                    if 1 in sem: c['nonidle_in_semantic_but_failed?'] += 1
                    else:
                        cnt = Counter(sem)
                        if cnt:
                            top = cnt.most_common(1)[0][0]
                            c[f'no_nonidle_pred_majority_{STATES[top]}'] += 1
                    if 4 in sem: c['contains_backchannel_prediction'] += 1
                    if 2 in sem or 3 in sem: c['contains_complete_or_incomplete_prediction'] += 1
                    if 0 in sem: c['contains_idle_prediction'] += 1
                else:
                    # BC B0 safe -> new interrupt: N appears in semantic
                    c['nonidle_in_BC_semantic'] += 1
                    if 2 in sem: c['contains_complete_prediction'] += 1
                    cnt = Counter(sem)
                    if sem:
                        top = cnt.most_common(1)[0][0]
                        c[f'first_or_majority_class_{STATES[top]}'] += 1
                # first nonidle index within semantic
            causes[f'B0_good->{new}_bad_{kind}'] = dict(n=len(bad), categories=dict(c))
            # representative samples: up to 3 with actions
            reps[f'B0_good->{new}_bad_{kind}'] = []
            for k in bad[:3]:
                e = event_index[k]; entry = next(x for x in per_event if (x['kind'],x['id'],x['event'])==k)
                reps[f'B0_good->{new}_bad_{kind}'].append(dict(
                    kind=k[0], id=k[1], event=k[2], source=entry['source'], language=entry['language'],
                    anchor=e.anchor, window=list(e.window), semantic=list(e.semantic), short=e.short,
                    gold=entry['gold'][:120], B0=entry['models']['B0'], other=entry['models'][new]))

    summary = dict(n_models={k: len(v) if v else None for k,v in dev.items()},
                   transitions=transitions, confusion=model_kinds, causes=causes,
                   missing_models=[k for k,v in dev.items() if v is None])
    json.dump(summary, open(OUT/'fixed_sample_summary.json','w'), ensure_ascii=False, indent=2)
    json.dump(reps, open(OUT/'representative_samples.json','w'), ensure_ascii=False, indent=2)
    print('wrote fixed_sample_summary.json, per_event_predictions.jsonl, representative_samples.json')
    for pair in transitions:
        print('TRANS', pair, {k: v['good_transitions'] for k,v in transitions[pair].items()})

def dist_tmp(c):
    n=sum(c.values())
    return {str(k): int(c.get(k,0)) for k in range(5)} | {'n': int(n)}

if __name__ == '__main__':
    main()
