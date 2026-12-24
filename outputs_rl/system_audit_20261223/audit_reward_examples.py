#!/usr/bin/env python3
"""Read-only hand-checkable reward examples using actual soulx_rl code."""
import json, sys
from pathlib import Path
ROOT = Path('/data/s00930307/2012_training/rl-training-20261222')
sys.path.insert(0, str(ROOT))
from soulx_rl.events import Event
from soulx_rl.reward import score

def run_examples():
    out = []
    def rec(label, event, actions, weights=(1.0, 1.0)):
        r = score(event, actions, *weights)
        out.append(dict(label=label, weights=list(weights), actions=actions, **{k: r[k] for k in
                 ('kind','mode','short','outcome','E','S','L','reward','positions','first','delta')},
                 extra={k: v for k, v in r.items() if k in ('recognition','nonidle','takeover','idle','hits')}))
    # Complete short: window=(1,2,3), anchor=2 (gold complete at block 2)
    e_short = Event('C', (1, 2, 3), 2, short=True)
    e_short_ms = Event('C', (1, 2, 3), 2, times=(0, 320, 480, 640), gold_ms=320, short=True)
    e_norm = Event('C', (1, 2, 3, 4), 2)
    rec('C short anchor-complete (not early)', e_short, [0, 1, 2, 0])
    rec('C short early (p=1, delta=-160)', e_short, [0, 2, 2, 0])
    rec('C short anchor-complete J0 weights=0', e_short, [0, 1, 2, 0], weights=(0, 0))
    rec('C short early J0 weights=0', e_short, [0, 2, 2, 0], weights=(0, 0))
    # Complete normal: timely delta=0, early delta=-160, missing, aux delta=640? window enough blocks not needed if p in window
    rec('C normal timely (p=2, delta=0)', e_norm, [0, 0, 2, 0, 0])
    rec('C normal early (p=1, delta=-160)', e_norm, [0, 2, 2, 0, 0])
    rec('C normal missing', e_norm, [0, 0, 0, 0, 0])
    e_norm_aux = Event('C', (1, 2, 3, 4, 5, 6), 2)
    rec('C normal aux (p=6, delta=640)', e_norm_aux, [0, 0, 0, 0, 0, 0, 2])
    rec('C normal late (p=7, delta=800? no; p=8 delta=960)', Event('C', (1,2,3,4,5,6,7,8), 2), [0,0,0,0,0,0,0,0,2])
    # Incomplete: window=(0,1,2,3), anchor=0 start of incomplete run, pause=(0,1,2)
    e_i = Event('I', (0, 1, 2, 3), 0, pause=(0, 1, 2))
    rec('I safe (no complete; anchor predicted I)', e_i, [3, 1, 0, 0])
    rec('I pause takeover (p=1 in pause)', e_i, [3, 2, 0, 0])
    rec('I recovery after pause (p=3 in speech)', e_i, [3, 1, 1, 2])
    rec('I safe anchor nonidle', e_i, [1, 1, 0, 0])
    # Backchannel: window=semantic=(0,1,2), anchor=0
    e_bc = Event('BC', (0, 1, 2), 0, semantic=(0, 1, 2))
    rec('BC BC/BC/BC', e_bc, [4, 4, 4])
    rec('BC N/BC/BC', e_bc, [1, 4, 4])
    rec('BC ID/ID/ID', e_bc, [0, 0, 0])
    rec('BC N/BC/BC J0 weights=0', e_bc, [1, 4, 4], weights=(0, 0))
    # Barge-in block_proxy: semantic=(0,1)
    e_bi = Event('BI', (0, 1), 0, semantic=(0, 1))
    rec('BI block_proxy N/N', e_bi, [1, 1])
    rec('BI block_proxy BC/N', e_bi, [4, 1])
    rec('BI block_proxy BC/BC', e_bi, [4, 4])
    rec('BI block_proxy N/BC J0', e_bi, [1, 4], weights=(0, 0))
    # Barge-in ms: times per block; gold_ms=50 -> delta for p0=50, p1=450
    e_bi_ms = Event('BI', (0, 1), 0, semantic=(0, 1), times=(100, 500), gold_ms=50, end_ms=500)
    rec('BI ms N/N (p0 delta=50 -> success,L=1)', e_bi_ms, [1, 1])
    rec('BI ms BC/N (p1 delta=450 -> success,L=-0.5)', e_bi_ms, [4, 1])
    rec('BI ms BC/BC (miss)', e_bi_ms, [4, 4])
    e_bi_ms_late = Event('BI', (0, 1), 0, semantic=(0, 1), times=(80, 500), gold_ms=60, end_ms=500)
    rec('BI ms N/N (p0 delta=20 <50 -> miss)', e_bi_ms_late, [1, 1])
    # Write
    (ROOT / 'outputs_rl/system_audit_20261223/reward_examples.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for r in out:
        print(f"{r['label']}: actions={r['actions']} E={r['E']} S={r['S']} L={r['L']} reward={r['reward']} outcome={r['outcome']} positions={r['positions']}")

def trajectory_example():
    """Use an in-memory tiny SoulX model (not any server checkpoint) to show a real code trajectory."""
    import torch
    from unittest.mock import patch
    from transformers import Qwen3Config
    from soulx_swift.model import SoulXQwen3ForStatePrediction as Model
    from soulx_rl.policy import collect, replay
    LAYOUT = dict(header_token_ids=[1,2], state_token_ids=[5,6,3,4,7], codebook_size=4, audio_token_ids=[8,9,10,11])
    torch.manual_seed(123)
    model = Model(Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32, num_attention_heads=2,
                              num_key_value_heads=1, head_dim=8, num_hidden_layers=1, soulx_layout=LAYOUT))
    model.config.soulx_history = {}
    model.eval()
    ids = [1, 2] + [8, 9, 4] * 3
    e = Event('BC', (0, 1, 2), 0, semantic=(0, 1, 2))
    group, active = collect(model, ids, e, LAYOUT, weights=(1.0, 1.0), size=4, temperature=1.0, diagnose=True)
    rewards = torch.tensor([t['result']['reward'] for t in group], dtype=torch.float32)
    mean, std = rewards.mean().item(), rewards.std(unbiased=False).item()
    out = dict(note='in-memory tiny model; not any server checkpoint; no checkpoint modified',
               event=dict(kind=e.kind, window=e.window, anchor=e.anchor, semantic=e.semantic),
               group_active=active, reward_mean=mean, reward_std=std, trajectories=[])
    for i, t in enumerate(group):
        logs = replay(model, ids, t['actions'], LAYOUT, temperature=1.0)
        old = t['old'].tolist()
        chosen = [logs[j, a].item() for j, a in enumerate(t['actions'])]
        out['trajectories'].append(dict(i=i, actions=t['actions'], old_logp=old, replay_logp=chosen,
                                        old_replay_abs_diff=[abs(a-b) for a,b in zip(old, chosen)],
                                        reward=t['result']['reward'], outcome=t['result']['outcome'],
                                        E=t['result']['E'], S=t['result']['S'], L=t['result']['L'],
                                        adv=t['adv'], positions=t['result']['positions']))
    # In-memory one-step synthetic update on the tiny diagnostic model only, to show logp change.
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    before = out['trajectories'][0]['old_logp']
    loss = 0.0
    for t in group:
        logs = replay(model, ids, t['actions'], LAYOUT, temperature=1.0)
        chosen = logs.gather(1, torch.tensor(t['actions'])[:, None]).squeeze(1)
        mask = t['result']['positions']
        loss = loss - (chosen[mask] * t['adv']).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    actions = group[0]['actions']
    logs_after = replay(model, ids, actions, LAYOUT, temperature=1.0)
    after = logs_after.gather(1, torch.tensor(actions)[:, None]).squeeze(1).tolist()
    out['tiny_synthetic_update'] = dict(before_logp=before, after_logp=after,
                                        delta=[a-b for a,b in zip(after, before)])
    (ROOT / 'outputs_rl/system_audit_20261223/trajectory_example.json').write_text(json.dumps(out, indent=2))
    print('trajectory example written; active=', active, 'rewards=', rewards.tolist(), 'old/new diff=',
          out['trajectories'][0]['old_replay_abs_diff'], 'update delta=', out['tiny_synthetic_update']['delta'])

if __name__ == '__main__':
    run_examples()
    trajectory_example()
