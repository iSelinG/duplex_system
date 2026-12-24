#!/usr/bin/env python3
"""Read-only mask length statistics for train/val events using actual event rules."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT=Path('/data/s00930307/2012_training/rl-training-20261222')
sys.path.insert(0,str(ROOT))
from soulx_swift.data import STATES
from soulx_rl.events import extract
DATA=Path('/data/s00930307/vad_data_pipline/api_relabel')
TRAIN=DATA/'train_v3_api/train.jsonl'; VAL=DATA/'train_v3_api/val.jsonl'; MAN=DATA/'manifests/v3_api_ready.jsonl'
OUT=ROOT/'outputs_rl/system_audit_20261223'
STATE_IDX={s:i for i,s in enumerate(STATES)}; TOK=re.compile(r'<\|user_([a-z]+)\|>')
KINDS=('C','I','BC','BI')

def q(a):
 x=np.asarray(a,dtype=float)
 return dict(n=int(x.size),mean=round(float(x.mean()),3),p50=round(float(np.percentile(x,50)),3),p90=round(float(np.percentile(x,90)),3),min=int(x.min()),max=int(x.max())) if x.size else {}

meta={}
for line in open(MAN):
 r=json.loads(line); meta[r['id']]={'screening':r.get('screening') or {}}
res={}
for split,path in [('train',TRAIN),('val',VAL)]:
 gold=defaultdict(list); miss=defaultdict(list); anchor_off=defaultdict(list); win=defaultdict(list); sem=defaultdict(list)
 for line in open(path):
  r=json.loads(line); cid=r['id']; y=[STATE_IDX[m] for m in TOK.findall(r['messages'][0]['content'])]
  for e in extract(y,meta.get(cid,{})):
   w=e.window
   if e.kind=='C':
    hits=[b for b in w if y[b]==2]; p=hits[0] if hits else None
    if p is None: mg=len(w); mm=len(w)
    else:
     base={b for b in w if b<=p}
     if e.short: base.add(e.anchor)
     mg=len(base); mm=len(w)
    gold[e.kind].append(mg); miss[e.kind].append(mm); anchor_off[e.kind].append(e.anchor-w[0])
   elif e.kind=='I':
    hits=[b for b in w if y[b]==2]; p=hits[0] if hits else None
    if p is None: mg=len(set(w)|{e.anchor}); mm=len(set(w)|{e.anchor})
    else: mg=len({b for b in w if b<=p}|{e.anchor}); mm=len(set(w)|{e.anchor})
    gold[e.kind].append(mg); miss[e.kind].append(mm); anchor_off[e.kind].append(e.anchor-w[0])
   elif e.kind=='BC':
    n=len(set(w)|set(e.semantic)); gold[e.kind].append(n); miss[e.kind].append(n)
   else:
    n=len(set(e.semantic)); gold[e.kind].append(n); miss[e.kind].append(n)
   win[e.kind].append(len(w)); sem[e.kind].append(len(e.semantic))
 res[split]={k:dict(gold_mask=q(gold[k]),miss_mask=q(miss[k]),window=q(win[k]),semantic=q(sem[k]),anchor_offset=q(anchor_off[k]))
             for k in KINDS}
json.dump(res,open(OUT/'mask_stats.json','w'),indent=2)
print(json.dumps(res,indent=1)[:5000])
