#!/usr/bin/env python3
"""Read-only CPU probe of real checkpoints; no parameter changes, no GPU."""
import json, re, sys, time
from pathlib import Path
import torch
ROOT=Path('/data/s00930307/2012_training/rl-training-20261222')
sys.path.insert(0,str(ROOT))
from transformers import AutoConfig
from soulx_swift.model import SoulXQwen3ForStatePrediction as Model
from soulx_swift.data import STATES, STATE_TOKENS
from soulx_rl.data import encode
from soulx_rl.events import extract
from soulx_rl.policy import rollout, replay
OUT=ROOT/'outputs_rl/system_audit_20261223'
CKPT='/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/out_2ep/checkpoint-1370'
VAL='/data/s00930307/vad_data_pipline/api_relabel/train_v3_api/val.jsonl'
MAN='/data/s00930307/vad_data_pipline/api_relabel/manifests/v3_api_ready.jsonl'
TOK=re.compile(r'<\|user_([a-z]+)\|>'); SIDX={s:i for i,s in enumerate(STATES)}

def load_model(path):
 t=time.time(); cfg=AutoConfig.from_pretrained(path); layout=cfg.soulx_layout
 m=Model.from_pretrained(path,dtype=torch.float32,attn_implementation='sdpa',output_loading_info=True)
 model,info=m; assert not info['missing_keys'] and not info['mismatched_keys']
 model.config.soulx_history={}; model.eval()
 print('loaded',path,'in',round(time.time()-t,1),'s'); return model,layout

def main():
 model,layout=load_model(CKPT)
 meta={'v3_554502':{'screening':{'state':''}}}
 rows={}
 for l in open(VAL):
  r=json.loads(l); rows[r['id']]=r
 # 4.1 shortened real example
 rid='v3_554502'; row=rows[rid]; ids,y=encode(row,layout,640)
 y_parsed=[SIDX[m] for m in TOK.findall(row['messages'][0]['content'])]
 print('example id',rid,'block_count',len(y),'first y',y[:6],'parsed',y_parsed[:6])
 print('header ids',ids[:2],'gold state token ids for first 3',[layout['state_token_ids'][v] for v in y[:3]])
 print('block0 audio',ids[2:4],'state_input',ids[4],'block1 audio',ids[5:7],'state_input',ids[7])
 inp=torch.tensor([ids[:8]])
 with torch.no_grad(): out=model(input_ids=inp,use_cache=False).logits[0]
 probs=torch.softmax(out.float(),-1)
 ex=dict(id=rid, block_count=len(y), first_gold_classes=y[:3],
         header_ids=ids[:2], audio_tokens_first2=[ids[2:4],ids[5:7]], state_input_ids_first2=[ids[4],ids[7]],
         state_token_map={s:layout['state_token_ids'][i] for i,s in enumerate(STATES)},
         logits_positions=[3,6], target_positions=[4,7], target_classes=y[:2],
         logits_shape=list(out.shape),
         top_class_at_pos3=int(out[3].argmax()), top_prob_at_pos3=float(probs[3].max()),
         probs_at_pos3=[round(float(x),4) for x in probs[3]],
         top_class_at_pos6=int(out[6].argmax()), top_prob_at_pos6=float(probs[6].max()),
         probs_at_pos6=[round(float(x),4) for x in probs[6]])
 print(json.dumps(ex,ensure_ascii=False)[:1200])
 json.dump(ex,open(OUT/'model_input_example.json','w'),ensure_ascii=False,indent=2)
 # Old vs replay logp for 4 real val events on B0 checkpoint CPU
 evs=[]
 for l in open(VAL):
  r=json.loads(l); yv=[SIDX[m] for m in TOK.findall(r['messages'][0]['content'])]
  ev=extract(yv,meta.get(r['id'],{}))
  for j,e in enumerate(ev):
   if e.kind in ('BC','BI') and 5 <= e.stop <= 14:
    evs.append((r['id'],j,e,yv))
   if len(evs)>=4: break
  if len(evs)>=4: break
 diffs=[]; times=[]
 for cid,j,e,yv in evs:
  t=time.time(); actions,old=rollout(model,ids if cid==rid else encode(rows[cid],layout,640)[0],e.stop,layout,temperature=1.0)
  logs=replay(model, encode(rows[cid],layout,640)[0], actions, layout, temperature=1.0)
  new=logs.gather(1,torch.tensor(actions)[:,None]).squeeze(1)
  d=(old-new).abs()
  diffs.extend(d.tolist()); times.append(time.time()-t)
  print('old/new',cid,e.kind,'stop',e.stop,'max_abs',float(d.max()),'mean_abs',float(d.mean()),'sec',round(times[-1],1))
 res=dict(checkpoint=CKPT,model_type='real checkpoint-1370 on CPU fp32',n_events=len(evs),old_replay_abs_diff=dict(n=len(diffs),mean=sum(diffs)/len(diffs),max=max(diffs),min=min(diffs)),seconds= times)
 json.dump(res,open(OUT/'old_replay_logp_probe.json','w'),indent=2)
 print('done old/replay',res['old_replay_abs_diff'])
if __name__=='__main__': main()
