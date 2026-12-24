#!/usr/bin/env python3
"""CPU-only fixed-subset probability/entropy diagnostics on real checkpoints; no parameter changes."""
import json, re, sys, time, math
from collections import Counter, defaultdict
from pathlib import Path
import torch, numpy as np
ROOT=Path('/data/s00930307/2012_training/rl-training-20261222')
sys.path.insert(0,str(ROOT))
from transformers import AutoConfig
from soulx_swift.model import SoulXQwen3ForStatePrediction as Model
from soulx_swift.data import STATES
from soulx_rl.data import encode
from soulx_rl.events import extract
OUT=ROOT/'outputs_rl/system_audit_20261223'
VAL=Path('/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/val.jsonl')
MAN=Path('/data/s00930307/vad_data_pipline/api_relabel/manifests/v3_api_ready.jsonl')
CKPT='/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/out_2ep/checkpoint-1370'
MODELS={'B0':CKPT,'J1':str(ROOT/'outputs_rl/J1/final'),'C1':str(ROOT/'outputs_rl/C1/final'),'D1':str(ROOT/'outputs_rl/D1/final')}
TOK=re.compile(r'<\|user_([a-z]+)\|>'); SIDX={s:i for i,s in enumerate(STATES)}

@torch.no_grad()
def greedy_with_probs(model, ids, stop, layout):
    model.eval()
    device=next(model.parameters()).device
    states=torch.tensor(layout['state_token_ids'],device=device)
    inputs=torch.tensor(ids,device=device)
    history=inputs[:2]; cache=None
    actions=[]; probs=[]; ents=[]
    for b in range(stop):
        audio=inputs[2+3*b:4+3*b]
        out=model(input_ids=torch.cat((history,audio))[None],past_key_values=cache,use_cache=True)
        cache=out.past_key_values
        p=torch.softmax(out.logits[0,-1].float(),-1)
        action=int(p.argmax())
        actions.append(action); probs.append(p.cpu()); ents.append(float(-(p.clamp_min(1e-12)*p.clamp_min(1e-12).log()).sum()))
        history=states[action].reshape(1)
    return actions, probs, ents

def q(vals):
    a=np.asarray(vals,dtype=float)
    if not a.size: return {}
    return dict(n=int(a.size),mean=round(float(a.mean()),4),p10=round(float(np.percentile(a,10)),4),
                p50=round(float(np.percentile(a,50)),4),p90=round(float(np.percentile(a,90)),4),min=round(float(a.min()),4),max=round(float(a.max()),4))

def main():
    meta={}
    for line in open(MAN):
        r=json.loads(line); meta[r['id']]={'screening':r.get('screening') or {}}
    rows={}; events={}
    for line in open(VAL):
        r=json.loads(line); cid=r['id']; rows[cid]=r
        y=[SIDX[m] for m in TOK.findall(r['messages'][0]['content'])]
        events[cid]=(y,list(extract(y,meta.get(cid,{}))))
    # deterministic fixed subset: 5 normal C +43 short C, 48 I, 48 BC, 48 BI
    sel=[]
    bykind=defaultdict(list)
    for cid,(y,evs) in events.items():
        for j,e in enumerate(evs): bykind[e.kind].append((cid,j,e,y))
    for k in ('C','I','BC','BI'):
        arr=sorted(bykind[k], key=lambda x:(x[0],x[1]))
        if k=='C':
            normals=[x for x in arr if not x[2].short]
            shorts=[x for x in arr if x[2].short]
            chosen=normals+shorts[:max(0,48-len(normals))]
        else: chosen=arr[:48]
        sel.extend([(k,cid,j,e,y) for cid,j,e,y in chosen])
    print('selected', {k:sum(1 for x in sel if x[0]==k) for k in ('C','I','BC','BI')})
    layout=AutoConfig.from_pretrained(CKPT).soulx_layout
    enc={cid:encode(rows[cid],layout,640) for cid in rows}
    out={}
    for mname,path in MODELS.items():
        t0=time.time()
        model,info=Model.from_pretrained(path,dtype=torch.float32,attn_implementation='sdpa',output_loading_info=True)
        assert not info['missing_keys'] and not info['mismatched_keys'], info
        model.config.soulx_history={}; model.eval()
        mk={}
        per_kind=defaultdict(lambda: dict(all_probs=[], key_probs=[], event_means=[], target_probs=[], diff_np_bc=[], ents_key=[], ents_all=[],
                                         pos_probs=defaultdict(list), anchor_complete_prob=[], tail_complete_prob=[],
                                         pred_conf=[[0]*5 for _ in range(5)], key_acc=[]))
        for kind,cid,j,e,y in sel:
            ids,_=enc[cid]
            actions, probs, ents = greedy_with_probs(model, ids, e.stop, layout)
            key = list(e.semantic) if kind in ('BC','BI') else list(e.window)
            key=[b for b in key if b < len(probs)]
            rec=per_kind[kind]
            for b,p in enumerate(probs):
                pv=[float(x) for x in p]
                rec['all_probs'].append(pv); rec['ents_all'].append(ents[b])
                rec['pred_conf'][y[b] if b < len(y) else 0][int(actions[b])] += 1
            ev_probs=[]
            for b in key:
                if b<len(y):
                    pv=[float(x) for x in probs[b]]
                    rec['key_probs'].append(pv); rec['target_probs'].append(pv[y[b]])
                    rec['diff_np_bc'].append(pv[1]-pv[4]); rec['ents_key'].append(ents[b])
                    rec['key_acc'].append(int(actions[b]==y[b]))
                    ev_probs.append(pv)
            if ev_probs: rec['event_means'].append(np.mean(ev_probs,axis=0).tolist())
            if kind in ('BC','BI'):
                for ii,b in enumerate(e.semantic):
                    if b<len(probs):
                        bucket='first' if ii==0 else 'second' if ii==1 else 'later'
                        rec['pos_probs'][bucket].append([float(x) for x in probs[b]])
                        if b<len(y): rec['pos_probs'][bucket+'_goldp'].append(float(probs[b][y[b]]))
            if kind=='C':
                if e.anchor < len(probs): rec['anchor_complete_prob'].append(float(probs[e.anchor][2]))
                for b in range(e.anchor+1, min(len(probs), e.stop)):
                    rec['tail_complete_prob'].append(float(probs[b][2]))
        for kind,rec in per_kind.items():
            key_probs=np.asarray(rec['key_probs']) if rec['key_probs'] else np.zeros((0,5))
            all_probs=np.asarray(rec['all_probs']) if rec['all_probs'] else np.zeros((0,5))
            entry=dict(n_events=sum(1 for x in sel if x[0]==kind), n_key_blocks=len(rec['key_probs']),
                       all_blocks_mean_prob={STATES[i]: oround(float(all_probs[:,i].mean()) if len(all_probs) else None) for i in range(5)},
                       key_region_micro_mean_prob={STATES[i]: oround(float(key_probs[:,i].mean()) if len(key_probs) else None) for i in range(5)},
                       key_region_macro_mean_prob={STATES[i]: oround(float(np.mean([x[i] for x in rec['event_means']])) if rec['event_means'] else None) for i in range(5)},
                       target_prob=q(rec['target_probs']), p_nonidle_minus_backchannel=q(rec['diff_np_bc']),
                       entropy_key=q(rec['ents_key']), entropy_all=q(rec['ents_all']),
                       key_region_accuracy_micro=oround(float(np.mean(rec['key_acc'])) if rec['key_acc'] else None),
                       greedy_confusion=rec['pred_conf'])
            if kind in ('BC','BI'):
                ps={}
                for bucket in ('first','second','later'):
                    vals=np.asarray(rec['pos_probs'][bucket]) if rec['pos_probs'][bucket] else np.zeros((0,5))
                    ps[bucket]=dict(n=int(len(vals)), mean_prob={STATES[i]: oround(float(vals[:,i].mean()) if len(vals) else None) for i in range(5)},
                                    gold_prob=q(rec['pos_probs'][bucket+'_goldp']))
                entry['semantic_position']=ps
            if kind=='C':
                entry['gold_anchor_P_complete']=q(rec['anchor_complete_prob'])
                entry['post_anchor_P_complete']=q(rec['tail_complete_prob'])
            mk[kind]=entry
        out[mname]=dict(checkpoint=path, seconds=round(time.time()-t0,1), kinds=mk)
        print(mname,'done in',round(time.time()-t0,1),'s')
        # free
        del model; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    json.dump(out,open(OUT/'probability_diagnostics.json','w'),ensure_ascii=False,indent=2)
    print('wrote probability_diagnostics.json')

def oround(x):
    return None if x is None else round(float(x),4)

if __name__=='__main__': main()
