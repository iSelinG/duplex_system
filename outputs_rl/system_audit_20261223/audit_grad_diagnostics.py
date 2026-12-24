#!/usr/bin/env python3
"""CPU-only offline gradient diagnostic on state_head for a fixed checkpoint.
No optimizer.step, no parameter writes, no GPU. Computes BC/BI policy loss, KL, CE grads
for fixed small batches and rollout seeds; saves JSON under the audit directory.
Usage: python audit_grad_diagnostics.py --checkpoint <path> --name C1
"""
import argparse, json, re, sys, time, math
from collections import defaultdict
from pathlib import Path
import torch, torch.nn.functional as F
ROOT=Path('/data/s00930307/2012_training/rl-training-20261222')
sys.path.insert(0,str(ROOT))
from transformers import AutoConfig
from soulx_swift.model import SoulXQwen3ForStatePrediction as Model
from soulx_swift.data import STATES
from soulx_rl.data import encode
from soulx_rl.events import extract
from soulx_rl.policy import rollout, replay
from soulx_rl.reward import score
OUT=ROOT/'outputs_rl/system_audit_20261223'
VAL=Path('/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/val.jsonl')
MAN=Path('/data/s00930307/vad_data_pipline/api_relabel/manifests/v3_api_ready.jsonl')
TRAIN=Path('/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/train.jsonl')
POOLC=ROOT/'outputs_rl/data_pools/semanticvad_zh.jsonl'
CKPT='/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/out_2ep/checkpoint-1370'
TOK=re.compile(r'<\|user_([a-z]+)\|>'); SIDX={s:i for i,s in enumerate(STATES)}

def load_for_grad(path, train_head=True):
    model,info=Model.from_pretrained(path,dtype=torch.float32,attn_implementation='sdpa',output_loading_info=True)
    assert not info['missing_keys'] and not info['mismatched_keys'], info
    model.config.soulx_history={}
    for p in model.parameters(): p.requires_grad_(False)
    if train_head: model.state_head.weight.requires_grad_(True)
    model.eval(); return model

def norm(g):
    return float(g.float().norm()) if g is not None else None

def cosine(a,b):
    if a is None or b is None: return None
    na=float(a.float().norm()); nb=float(b.float().norm())
    if na==0 or nb==0: return None
    return float((a.float()*b.float()).sum()/(na*nb))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--name',required=True)
    ap.add_argument('--batches',type=int,default=2); ap.add_argument('--seeds',type=int,default=2)
    ap.add_argument('--group_size',type=int,default=4)
    args=ap.parse_args()
    torch.set_num_threads(min(64, torch.get_num_threads()))
    layout=AutoConfig.from_pretrained(CKPT).soulx_layout
    meta={}
    for line in open(MAN):
        r=json.loads(line); meta[r['id']]={'screening':r.get('screening') or {}}
    rows={}; events=[]
    for line in open(VAL):
        r=json.loads(line); cid=r['id']; rows[cid]=r
        y=[SIDX[m] for m in TOK.findall(r['messages'][0]['content'])]
        for j,e in enumerate(extract(y,meta.get(cid,{}))):
            if e.kind in ('BC','BI') and 4 <= e.stop <= 24:
                events.append((e.kind,cid,j,e,y))
    events.sort(key=lambda x:(x[0],x[1],x[2]))
    bc=[x for x in events if x[0]=='BC']; bi=[x for x in events if x[0]=='BI']
    batches=[]
    for b in range(args.batches):
        bb=bc[b*4:(b+1)*4]; bii=bi[b*4:(b+1)*4]
        if len(bb)<4 or len(bii)<4: break
        batches.append(bb+bii)
    print('batches',len(batches),'bc/bi per batch',4,4)
    # fixed CE clips: first 4 train rows and first 4 Pool C rows
    ce_replay=[]; ce_sem=[]
    for path,store,n in [(TRAIN,ce_replay,4),(POOLC,ce_sem,4)]:
        for line in open(path):
            r=json.loads(line)
            try: ids,y=encode(r,layout,640)
            except Exception: continue
            store.append((r.get('id'),ids,y))
            if len(store)>=n: break
    print('ce clips', [x[0] for x in ce_replay], [x[0] for x in ce_sem])
    model=load_for_grad(args.checkpoint, True)
    ref=load_for_grad(CKPT, False)
    w=model.state_head.weight
    alpha=0.1; beta=0.02; lam=0.1
    # Precompute CE gradients (depends only on weights, not rollout seed)
    def ce_grad(clips):
        total=None
        for cid,ids,y in clips:
            loss=supervised_loss_local(model,ids,y,layout)
            g=torch.autograd.grad(loss,w)[0].detach()
            g=g/clips.__len__()
            total = g if total is None else total+g
            del loss
        return total
    # cannot reuse identical graph names; call helper after definition below
    def supervised_loss_local(model, ids, labels, layout):
        logs=replay(model,ids,labels,layout)
        return F.nll_loss(logs,torch.tensor(labels,device=logs.device))
    g_ce_replay=ce_grad(ce_replay); g_ce_sem=ce_grad(ce_sem)
    g_ce_mix=0.9*g_ce_replay+0.1*g_ce_sem
    ce_stats=dict(ce_replay_norm=norm(g_ce_replay), ce_sem_norm=norm(g_ce_sem), ce_mix_norm=norm(g_ce_mix),
                  ce_replay_weighted_norm=norm(alpha*g_ce_replay), ce_mix_weighted_norm=norm(alpha*g_ce_mix),
                  ce_replay_clips=[x[0] for x in ce_replay], ce_sem_clips=[x[0] for x in ce_sem])
    print('CE grad norms',ce_stats)
    results=[]
    for bidx,batch in enumerate(batches):
        for seed in range(args.seeds):
            torch.manual_seed(1000*bidx+seed)
            act_by_kind={}
            active_groups={'BC':0,'BI':0}
            for kind in ('BC','BI'):
                trajs=[]
                for kk,cid,j,e,y in [x for x in batch if x[0]==kind]:
                    ids,_=encode(rows[cid],layout,640)
                    group=[]
                    for _ in range(args.group_size):
                        actions,old=rollout(model,ids,e.stop,layout,temperature=1.0)
                        r=score(e,actions,1.0,1.0)
                        group.append(dict(ids=ids,actions=actions,old=old,result=r))
                    rewards=torch.tensor([t['result']['reward'] for t in group],dtype=torch.float32)
                    std=float(rewards.std(unbiased=False))
                    if std>=1e-6:
                        active_groups[kind]+=1
                        for t,adv in zip(group,(rewards-rewards.mean())/(std+1e-6)):
                            t['adv']=float(adv)
                            with torch.no_grad():
                                t['ref']=replay(ref,ids,actions,layout,temperature=1.0).cpu()
                            trajs.append(t)
                act_by_kind[kind]=trajs
            total_active=len(act_by_kind['BC'])+len(act_by_kind['BI'])
            res=dict(batch=bidx,seed=seed,active_BC_groups=active_groups['BC'],active_BI_groups=active_groups['BI'],
                     active_BC_trajs=len(act_by_kind['BC']),active_BI_trajs=len(act_by_kind['BI']),total_active=total_active)
            if total_active==0:
                results.append(res); continue
            grads={}
            for kind in ('BC','BI'):
                trajs=act_by_kind[kind]
                if not trajs:
                    grads[kind]=dict(policy_weighted=None,kl_weighted=None,policy_raw=None,kl_raw=None); continue
                pol_sum=None; kl_sum=None
                for t in trajs:
                    logs=replay(model,t['ids'],t['actions'],layout,temperature=1.0)
                    idx=torch.tensor(t['actions'])
                    chosen=logs.gather(-1,idx[:,None]).squeeze(-1)
                    ratio=(chosen-t['old'].to(logs.device)).exp()
                    un=ratio*t['adv']; cl=ratio.clamp(0.8,1.2)*t['adv']
                    mask=t['result']['positions']
                    pl=-torch.minimum(un,cl)[mask].mean()
                    kl=(logs.exp()*(logs-t['ref'].to(logs.device))).sum(-1)[mask].mean()
                    pol_sum = pl if pol_sum is None else pol_sum+pl
                    kl_sum = kl if kl_sum is None else kl_sum+kl
                gp_raw=torch.autograd.grad(pol_sum,w,retain_graph=True)[0].detach()/len(trajs)
                gk_raw=torch.autograd.grad(kl_sum,w,retain_graph=True)[0].detach()/len(trajs)
                gp_w=gp_raw*len(trajs)/total_active
                gk_w=gk_raw*len(trajs)/total_active
                grads[kind]=dict(policy_raw=gp_raw,kl_raw=gk_raw,policy_weighted=gp_w,kl_weighted=gk_w)
            kl_parts=[grads[k]['kl_weighted'] for k in ('BC','BI') if grads[k].get('kl_weighted') is not None]
            g_kl_total = sum(kl_parts, torch.zeros_like(w).detach()) if kl_parts else None
            for k in ('BC','BI'):
                gg=grads[k]
                res[f'{k}_policy_raw_norm']=norm(gg.get('policy_raw'))
                res[f'{k}_policy_weighted_norm']=norm(gg.get('policy_weighted'))
                res[f'{k}_kl_weighted_norm']=norm(gg.get('kl_weighted'))
            g_bc=grads['BC'].get('policy_weighted'); g_bi=grads['BI'].get('policy_weighted')
            res['kl_total_raw_sum_norm']=norm(g_kl_total)
            res['kl_total_weighted_norm']=norm(beta*g_kl_total) if g_kl_total is not None else None
            res['cos_BC_BI_policy']=cosine(g_bc,g_bi)
            res['cos_BC_CE_mix']=cosine(g_bc,g_ce_mix); res['cos_BI_CE_mix']=cosine(g_bi,g_ce_mix)
            res['cos_BC_CE_replay']=cosine(g_bc,g_ce_replay); res['cos_BI_CE_replay']=cosine(g_bi,g_ce_replay)
            res['cos_BC_KL']=cosine(g_bc,g_kl_total); res['cos_BI_KL']=cosine(g_bi,g_kl_total)
            res['cos_CE_KL']=cosine(g_ce_mix,g_kl_total)
            res['norm_BC_plus_BI_policy']=norm(g_bc+g_bi) if g_bc is not None and g_bi is not None else None
            total_g = (g_bc if g_bc is not None else torch.zeros_like(w)) + (g_bi if g_bi is not None else torch.zeros_like(w)) + alpha*g_ce_mix + (beta*g_kl_total if g_kl_total is not None else torch.zeros_like(w))
            res['norm_total_weighted_RL_policy_CE_KL']=norm(total_g)
            results.append(res)
            print('done',args.name,'batch',bidx,'seed',seed,'groups',res['active_BC_groups'],res['active_BI_groups'],'trajs',res['active_BC_trajs'],res['active_BI_trajs'],
                  'norms BC/BI/CE/CEw/KLw',res.get('BC_policy_weighted_norm'),res.get('BI_policy_weighted_norm'),
                  norm(g_ce_mix),res.get('CE_mix_weighted_norm',norm(alpha*g_ce_mix)),res['kl_total_weighted_norm'],
                  'cos BC-BI/BC-CE/BI-CE',res['cos_BC_BI_policy'],res['cos_BC_CE_mix'],res['cos_BI_CE_mix'],flush=True)
    # summarize numeric keys
    def summary(key):
        vals=[r[key] for r in results if isinstance(r.get(key),(int,float))]
        if not vals: return None
        return dict(n=len(vals),mean=round(sum(vals)/len(vals),6),min=round(min(vals),6),max=round(max(vals),6),
                    std=round(float(torch.tensor(vals,dtype=torch.float32).std(unbiased=False)),6))
    keys=sorted({k for r in results for k,v in r.items() if isinstance(v,(int,float))})
    summary_out={k:summary(k) for k in keys}
    out=dict(name=args.name,checkpoint=args.checkpoint,torch_threads=torch.get_num_threads(),
             gradient_target='state_head.weight only (backbone frozen/no-grad for diagnostic)',
             alpha=alpha,beta=beta,ce_lambda_diag=lam,group_size=args.group_size,
             ce_gradients=ce_stats,results=results,summary=summary_out)
    json.dump(out,open(OUT/f'grad_diagnostics_{args.name}.json','w'),indent=2,ensure_ascii=False)
    print('wrote',OUT/f'grad_diagnostics_{args.name}.json')
if __name__=='__main__': main()
