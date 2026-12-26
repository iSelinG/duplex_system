"""Run with python -m soulx_rl.train or accelerate launch -m soulx_rl.train."""
import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

import torch
import shutil
from accelerate import Accelerator
from accelerate.utils import set_seed
from transformers import AutoConfig
from soulx_swift.model import SoulXQwen3ForStatePrediction as Model
from . import pilot
from .first_trigger import credit_positions
from .window_likelihood import window_loss
from .events import KINDS
from .data import Dataset
from .evaluation import evaluate
from .policy import collect, replay
from .loss import grpo_loss, supervised_loss

STATE_NAMES = ("idle","nonidle","complete","incomplete","backchannel")


def grad_norm(loss, params):
    """CE 分支的独立梯度范数，仅用于诊断，不改变主目标反传。"""
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    total = torch.zeros((), device=loss.device)
    for g in grads:
        if g is not None:
            total += g.detach().float().pow(2).sum()
    return total.sqrt()


def arguments():
    """解析启动参数，把实验名展开成场景配额与奖励权重，并校验参数范围。"""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model","data","manifest","val","val-manifest","out","resume"):
        p.add_argument("--"+name, required=name in ("model","data","out"))
    p.add_argument("--experiment",choices=["J0","J1","J2","J3","B0","S-C","S-I","S-BC","S-BI"],default="J1")
    p.add_argument("--rounds",type=int)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--lr",type=float,default=1e-6)
    p.add_argument("--save-every",type=int,default=50)
    p.add_argument("--eval-every",type=int,default=20)
    p.add_argument("--ref-cpu",action="store_true")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--index-only",action="store_true")
    p.add_argument("--trace",action="store_true")
    p.add_argument("--scene-counts", default="3,3,3,1", help="每轮 C,I,BC,BI 事件数")
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--update-epochs", type=int, default=2)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--kl-beta", type=float, default=.02)
    p.add_argument("--clip-epsilon", type=float, default=.2)
    p.add_argument("--semantic-weight", type=float)
    p.add_argument("--time-weight", type=float)
    p.add_argument("--sft-alpha", type=float)
    p.add_argument("--ce-data2", help="第二个 CE 数据源（例如 SemanticVAD-ZH JSONL）")
    p.add_argument("--ce-lambda", type=float, default=0.)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup-ratio", type=float, default=.05)
    p.add_argument("--max-grad-norm", type=float, default=1.)
    p.add_argument("--max-length", type=int, default=640)
    p.add_argument("--attn-impl", choices=["sdpa","eager","flash_attention_2"], default="sdpa")
    p.add_argument("--pilot", choices=pilot.EXPERIMENTS)
    p.add_argument("--rl-interval", type=int, default=4)
    p.add_argument("--ce-batch",type=int,default=128)
    p.add_argument("--ce-micro",type=int,default=8)
    p.add_argument("--event-weight",type=float,default=None)
    args = p.parse_args()
    if args.event_weight is None:
        del args.event_weight
    elif args.pilot not in pilot.PAIRED or not 0 < args.event_weight <= 1:
        p.error("event-weight 只用于新一轮配对实验，范围 (0,1]")
    if args.pilot:
        if not args.val or args.rl_interval < 1 or args.ce_lambda or args.experiment != "J1":
            p.error("pilot 需要 val、正间隔、默认 J1 入口且关闭第二 CE 池")
        if min(args.ce_batch,args.ce_micro) < 1:
            p.error("CE batch sizes must be positive")
        if args.rounds is None:
            args.rounds = 40
        args.scene_counts = "0,0,4,0"
        if args.pilot in pilot.PAIRED:
            args.scene_counts = "0,0,2,2"
        args.update_epochs, args.sft_alpha, args.kl_beta = 1, 1., 0.
        args.semantic_weight = .5 if args.pilot.endswith("-V2") else 0.
        args.time_weight = 0.
    try:
        counts = [int(x) for x in args.scene_counts.split(",")]
    except ValueError:
        p.error("scene-counts 需提供四个整数")
    if len(counts)!=4 or min(counts)<0 or sum(counts)==0:
        p.error("scene-counts 需要四个非负整数，合计大于零")
    exp = args.experiment
    args.scene_counts = [sum(counts)*int(exp=="S-"+k) for k in KINDS] if exp.startswith("S-") else counts
    if args.semantic_weight is None:
        args.semantic_weight = float(exp!="J0")
    if args.time_weight is None:
        args.time_weight = float(exp not in ("J0","J2"))
    if args.sft_alpha is None:
        args.sft_alpha = .1 if exp=="J3" else 0.
    if not all(math.isfinite(v) for v in vars(args).values() if isinstance(v,float)):
        p.error("所有浮点参数必须有限")
    if not 0 <= args.ce_lambda <= 1:
        p.error("ce-lambda 范围 [0,1]")
    if args.ce_lambda > 0 and (args.sft_alpha <= 0 or not args.ce_data2):
        p.error("混合 CE 需要 sft-alpha > 0 且提供 --ce-data2")
    if args.group_size < 2 or args.max_length < 5 or min(args.temperature,args.update_epochs,args.max_grad_norm)<=0:
        p.error("组大小至少为 2，序列长度至少为 5，温度、更新次数与梯度上限必须为正")
    if not 0 <= args.warmup_ratio < 1 or not 0 < args.clip_epsilon < 1:
        p.error("warmup-ratio 范围 [0,1)，clip-epsilon 范围 (0,1)")
    if min(args.kl_beta,args.weight_decay,args.semantic_weight,args.time_weight,args.sft_alpha)<0:
        p.error("奖励和损失权重必须非负")
    if args.rounds is None:
        args.rounds = 20 if args.experiment.startswith("S-") else 100
    if min(args.rounds,args.eval_every,args.save_every,args.lr)<=0:
        p.error("rounds, intervals and lr must be positive")
    return args


def load_model(path,dtype,attn="sdpa"):
    """按 Swift 原生模型类加载主干和五分类头，拒绝缺失权重或会随机改变历史的设置。"""
    model,info = Model.from_pretrained(path,dtype=dtype,attn_implementation=attn,output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(info)
    # 关闭 SFT 的历史扰动，回放时必须与采样动作完全一致。
    model.config.soulx_history = {}
    if model.config.attention_dropout:
        raise ValueError("replay requires zero attention_dropout")
    return model


def export_model(raw,state,source,target):
    """导出可直接用于裸模和系统验证的五态权重与分词器。"""
    raw.save_pretrained(target,state_dict=state)
    # 与 Swift 插件的 additional_saved_files 对齐，同时保留分词器及音频映射。
    for pattern in ("soulx_export.json","tokenizer*","special_tokens_map.json","vocab.json","merges.txt","added_tokens.json"):
        for path in Path(source).glob(pattern):
            if path.is_file():
                shutil.copy2(path,target/path.name)


def run(args):
    """从索引、采样、组内评分到参数更新和导出。B0 只评测，index-only 只扫描数据。"""
    exp = args.experiment
    small = args.pilot
    scale = pilot.RL.get(small, 0.) if small else 1.
    scale = getattr(args,"event_weight",scale)
    wl = small == "R-WL"
    group_size = 1 if wl else args.group_size
    counts = args.scene_counts
    weights = (args.semantic_weight,args.time_weight)
    if small:
        weights += (True,)
    alpha = args.sft_alpha
    lam = args.ce_lambda
    # 事件组不可跨卡拆分。向上取整，为每张卡安排相同次数的反向传播。
    world = int(os.environ.get("WORLD_SIZE",1))
    slots = group_size*math.ceil(sum(counts)/world)
    steps = slots+int(alpha>0)
    if small:
        steps = 1  # 单卡手动累积，逐条反传立即释放计算图
    acc = Accelerator(cpu=args.cpu,gradient_accumulation_steps=steps,
                      mixed_precision="no" if args.cpu else "bf16")
    if world != acc.num_processes:
        raise ValueError("WORLD_SIZE mismatch")
    ds = acc.state.deepspeed_plugin
    if small and (world != 1 or ds):
        raise ValueError("pilot requires single process without DeepSpeed")
    if ds:
        cfg = ds.deepspeed_config
        if ds.zero_stage != 2 or "optimizer" in cfg or "scheduler" in cfg:
            raise ValueError("use ZeRO-2 with optimizer/scheduler managed by trainer")
        cfg.update(train_micro_batch_size_per_gpu=1, gradient_accumulation_steps=steps,
                   train_batch_size=world*steps,gradient_clipping=args.max_grad_norm)
    set_seed(args.seed,device_specific=True)
    config = AutoConfig.from_pretrained(args.model)
    if not hasattr(config,"soulx_layout") or getattr(config,"soulx_objective",None)=="duplex_pure_ce":
        raise ValueError("需要 Swift 原生五分类全参 checkpoint，不能使用普通 Qwen 或全词表模型")
    layout = config.soulx_layout
    if len(set(layout["state_token_ids"])) != 5 or len(layout["header_token_ids"]) != 2:
        raise ValueError("检查点缺少完整的五态或两个任务头 Token")
    acc.print(small or "GRPO", dict(counts=counts, group_size=group_size, epochs=args.update_epochs,
                          accumulation=steps, semantic=weights[0], temporal=weights[1], ce=alpha,
                          ce_lambda=lam, ce_data2=args.ce_data2))
    data = Dataset(args.data,args.manifest,layout,args.max_length)
    acc.print("window types", dict(data.modes))
    acc.print("events", {k:len(v) for k,v in data.pool.items()})
    if not sum(map(len,data.pool.values())):
        raise ValueError("No scorable events")
    if small:
        val = Dataset(args.val,args.val_manifest or args.manifest,layout,args.max_length)
        if any(not val.pool[k] for k in KINDS):
            raise ValueError("pilot requires four validation scenes, check manifest")
        pools, events, plan = pilot.build(data,val,args)
        acc.print("分层抽样计划",plan)
        if args.index_only:
            val.close()
    if args.index_only:
        data.close()
        return
    root = Path(args.out)
    if root.resolve() == Path(args.model).resolve() or (not args.resume and (root/"config.json").exists()):
        raise ValueError("Choose a fresh output directory or specify --resume")
    acc.wait_for_everyone()
    if acc.is_main_process:
        root.mkdir(parents=True,exist_ok=True)
    acc.wait_for_everyone()
    dtype = torch.float32 if args.cpu else torch.bfloat16
    if exp=="B0":
        if acc.is_main_process:
            model = load_model(args.model,dtype,args.attn_impl).to(acc.device)
            result = evaluate(model,data,root/"baseline.jsonl")
            (root/"metrics.json").write_text(json.dumps(result,indent=2))
            acc.print(result)
        acc.wait_for_everyone()
        data.close()
        return
    if not small:
        data.sample(args.seed,counts)
        val = Dataset(args.val,args.val_manifest or args.manifest,layout,args.max_length) if args.val and acc.is_main_process else None
    ce2 = Dataset(args.ce_data2,None,layout,args.max_length) if alpha > 0 and lam > 0 else None
    if ce2 is not None:
        acc.print("ce data2", dict(path=args.ce_data2, rows=len(ce2.rows),
                                   events={k:len(v) for k,v in ce2.pool.items()}))
    # 全参更新，冻结的 SFT 只用于参考分布，不参与反向传播。
    model = load_model(args.model,torch.float32,args.attn_impl)
    model.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    if not small:
        ref = load_model(args.model,torch.float32 if args.ref_cpu else dtype,"sdpa" if args.ref_cpu else args.attn_impl)
        ref.eval().requires_grad_(False).to("cpu" if args.ref_cpu else acc.device)
    params = list(model.parameters())
    opt = torch.optim.AdamW([{"params":[p for p in params if p.ndim>1],"weight_decay":args.weight_decay},
                             {"params":[p for p in params if p.ndim<=1],"weight_decay":0.}],lr=args.lr)
    model,opt = acc.prepare(model,opt)
    raw = acc.unwrap_model(model)
    start = updates = 0
    contract = dict(model=args.model,data=args.data,manifest=args.manifest,world=world,
                    experiment=exp,seed=args.seed,rounds=args.rounds,lr=args.lr)
    contract.update({k:v for k,v in vars(args).items() if k not in
                     ("resume","out","trace","eval_every","save_every","index_only")})
    contract.update(accumulation=steps,zero_stage=2 if ds else 0)
    if small:
        contract["rl_weight"] = scale
        if small in pilot.PAIRED:
            contract.update(effective_group_size=group_size, objective=small)
        contract.update(plan)
    else:
        contract.pop("pilot")
        contract.pop("ce_micro")
        contract.pop("ce_batch")
        contract.pop("rl_interval")
    if args.resume:
        state = json.loads((Path(args.resume)/"progress.json").read_text())
        if state["contract"] != contract:
            raise ValueError("resume settings differ from saved run")
        acc.load_state(str(args.resume))
        start,updates = state["round"],state["updates"]
    if acc.is_main_process:
        (root/"config.json").write_text(json.dumps({**vars(args),**contract},indent=2))
    for rnd in range(start+1,args.rounds+1):
        # 第一阶段：整轮采完后才允许更新，旧概率在所有更新轮次中保持不变。
        if small:
            offsets, keys = pilot.schedule(pools,events,args,rnd)
            ce_rows = pilot.ce_batch(data,offsets)
            blocks = sum(len(y) for _,_,y in ce_rows)
        else:
            keys = data.sample(args.seed+rnd,counts)
        rl_ids = []
        batch = []
        stats = Counter()
        for key in keys[acc.process_index::world]:
            name,ids,event = data.get(key)
            rl_ids.append(name)
            group,active = collect(raw,ids,event,layout,weights,group_size,args.temperature,
                                   diagnose=True,project=small == "R-PROJ")
            for t in group:
                if wl:
                    t["window_event"] = event
                elif small in ("R-FIRST", "R-PROJ"):
                    t["result"]["positions"] = credit_positions(event,t["result"])
            stats[event.kind+"/groups"] += 1
            stats[event.kind+"/active"] += int(active)
            for t in group:
                for field in ("E","S","L","reward"):
                    stats[event.kind+"/"+field] += t["result"][field]/group_size
                stats[event.kind+"/reward_sq"] += t["result"]["reward"]**2/group_size
                stats[event.kind+"/adv"] += t["adv"]/group_size
                stats[event.kind+"/adv_sq"] += t["adv"]**2/group_size
                stats[event.kind+"/entropy"] += float(t["entropy"])/group_size
                for i,state in enumerate(STATE_NAMES):
                    stats[event.kind+"/prob_"+state] += float(t["probs"][i])/group_size
                if args.trace:
                    with (root/f"trace-{acc.process_index}.jsonl").open("a") as f:
                        f.write(json.dumps(dict(id=name,event=key%1024,round=rnd,actions=t["actions"],
                                                advantage=t["adv"],**t["result"]))+"\n")
                if active:
                    if not small:
                        t["ref"] = replay(ref,ids,t["actions"],layout,args.temperature).cpu()
                    batch.append(t)
        total = int(acc.reduce(torch.tensor(len(batch),device=acc.device),reduction="sum").item())
        if total or small:
            # 第二阶段：同分组不更新。缺少的轨迹以零损失补齐，保持各卡同步。
            if not small and len(batch)<slots:
                _,ids,_ = data.get(keys[0])
                dummy = dict(ids=ids,actions=[0],adv=0.,old=torch.zeros(1),
                             ref=torch.zeros(1,5),result=dict(positions=[0]))
            model.train()
            for epoch in range(args.update_epochs):
                planned = args.rounds*args.update_epochs
                warm = math.ceil(args.warmup_ratio*planned)
                mult = (updates+1)/warm if updates<warm else (planned-updates)/max(1,planned-warm)
                for g in opt.param_groups:
                    g["lr"] = args.lr*mult
                if small:
                    # 有效组为零时仍保留完整 CE 更新。所有损失共用一次裁剪与 AdamW 步进。
                    opt.zero_grad()
                    for j in range(0,len(ce_rows),args.ce_micro):
                        term = pilot.micro_loss(model,ce_rows[j:j+args.ce_micro],blocks,acc.device)
                        if not torch.isfinite(term):
                            raise FloatingPointError("pilot CE")
                        stats["ce"] += term.item()
                        acc.backward(term)
                    # 累积前后做差得到加权 RL 在五态头上的实际梯度，不额外反传。
                    head = raw.state_head.weight
                    ce_grad = head.grad.detach().float().clone()
                    # 同分组按零贡献计入分母，避免只剩一个活动组时意外放大更新。
                    denominator = len(keys)*group_size if small in pilot.PAIRED else total
                    for t in batch:
                        if wl:
                            logs = replay(model,t["ids"],t["actions"],layout,args.temperature)
                            term = window_loss(logs,t["window_event"])
                            policy = term.detach()
                        else:
                            term,policy,_ = grpo_loss(model,t,layout,0.,args.clip_epsilon,args.temperature)
                        if not torch.isfinite(term):
                            raise FloatingPointError("pilot RL")
                        stats["policy"] += policy.item()/denominator
                        acc.backward(term*(scale/denominator))
                    rl_grad = head.grad.detach().float()-ce_grad
                    cg,rg = float(ce_grad.norm()),float(rl_grad.norm())
                    cosine = float((rl_grad*ce_grad).sum())/(cg*rg) if cg and rg else None
                    norm = acc.clip_grad_norm_(model.parameters(),args.max_grad_norm)
                    if not torch.isfinite(norm):
                        raise FloatingPointError("pilot gradient")
                    opt.step()
                    opt.zero_grad()
                    updates += 1
                    continue
                for j in range(steps):
                    with acc.accumulate(model):
                        if j == slots:
                            ids,y = data.supervised(args.seed+updates*world+acc.process_index)
                            ce_replay = supervised_loss(model,ids,y,layout)
                            if ce2 is not None:
                                ids2,y2 = ce2.supervised(args.seed+updates*world+acc.process_index)
                                ce_sem = supervised_loss(model,ids2,y2,layout)
                                ce = (1-lam)*ce_replay+lam*ce_sem
                                stats["ce_replay"] += ce_replay.item()/args.update_epochs/world
                                stats["ce_sem"] += ce_sem.item()/args.update_epochs/world
                                stats["ce_replay_grad"] += grad_norm(ce_replay,params).item()/args.update_epochs/world
                                stats["ce_sem_grad"] += grad_norm(ce_sem,params).item()/args.update_epochs/world
                            else:
                                ce = ce_replay
                                stats["ce_replay"] += ce_replay.item()/args.update_epochs/world
                            stats["ce"] += ce.item()/args.update_epochs/world
                            objective = alpha*ce
                        else:
                            real = j < len(batch)
                            value,policy,kl = grpo_loss(
                                model,batch[j] if real else dummy,layout,
                                args.kl_beta,args.clip_epsilon,args.temperature)
                            # 分布式默认对各卡取平均，乘 world 才能按全局有效轨迹数归一化。
                            objective = value*(world/total if real else 0.)
                            if real:
                                stats["policy"] += policy.item()/args.update_epochs/total
                                stats["kl"] += kl.item()/args.update_epochs/total
                        if not torch.isfinite(objective):
                            raise FloatingPointError("non-finite loss")
                        # 抵消 Accelerate 对梯度累积步数的自动除法，归一化已在上面完成。
                        acc.backward(objective*steps)
                        if acc.sync_gradients:
                            if not ds:
                                acc.clip_grad_norm_(model.parameters(),args.max_grad_norm)
                            opt.step()
                            opt.zero_grad()
                            updates += 1
        names = ([k+"/"+v for k in KINDS for v in ("groups","active","E","S","L","reward","reward_sq","adv","adv_sq","entropy")]
                 + [k+"/prob_"+s for k in KINDS for s in STATE_NAMES]
                 + ["policy","kl","ce","ce_replay","ce_sem","ce_replay_grad","ce_sem_grad"])
        values = acc.reduce(torch.tensor([stats[k] for k in names],device=acc.device,dtype=torch.float32),reduction="sum")
        record = dict(zip(names,values.tolist()))
        for k in KINDS:
            groups = max(1,record[k+"/groups"])
            for field in ("E","S","L","reward","reward_sq","adv","adv_sq","entropy"):
                record[k+"/"+field] /= groups
            for state in STATE_NAMES:
                record[k+"/prob_"+state] /= groups
            record[k+"/reward_var"] = max(0., record[k+"/reward_sq"]-record[k+"/reward"]**2)
            record[k+"/adv_var"] = max(0., record[k+"/adv_sq"]-record[k+"/adv"]**2)
            record[k+"/active_frac"] = record[k+"/active"]/groups
        total_groups = max(1., sum(record[k+"/groups"] for k in KINDS))
        for state in STATE_NAMES:
            record["prob_"+state] = sum(record[k+"/prob_"+state]*record[k+"/groups"] for k in KINDS)/total_groups
        record["state_entropy"] = -sum(p*math.log(p) for p in (record["prob_"+s] for s in STATE_NAMES) if p > 0)
        record.update(round=rnd,updates=updates,valid_groups=total//group_size,
                      total_loss=scale*record["policy"]+args.kl_beta*record["kl"]+alpha*record["ce"],
                      lr=opt.param_groups[0]["lr"])
        if small:
            record.update(pilot=small,ce_ids=[r[0] for r in ce_rows],ce_blocks=blocks,
                          ce_state_counts=[sum(y.count(i) for _,_,y in ce_rows) for i in range(5)],
                          head_ce_norm=cg,head_weighted_rl_norm=rg,head_cosine=cosine,
                          rl_ids=rl_ids,rl_keys=keys,rl_weight=scale,grad_norm=float(norm),
                          rl_applied=bool(total),clock="model_greedy_no_postprocessing")
        if acc.is_main_process:
            if val and (rnd%args.eval_every==0 or rnd==args.rounds):
                record["dev"] = evaluate(raw,val,root/f"dev-{rnd}.jsonl")
                record["eval_seconds"] = json.loads((root/f"dev-{rnd}.timing.json").read_text())["seconds"]
                if small and rnd < args.rounds:
                    export_model(raw,acc.get_state_dict(model),args.model,root/f"candidate-{rnd}")
            with (root/"metrics.jsonl").open("a") as f:
                f.write(json.dumps(record)+"\n")
            print(record,flush=True)
        acc.wait_for_everyone()
        if rnd%args.save_every==0 or rnd==args.rounds:
            folder = root/f"state-{rnd}"
            acc.save_state(str(folder))
            if acc.is_main_process:
                (folder/"progress.json").write_text(json.dumps(dict(contract=contract,round=rnd,updates=updates)))
        acc.wait_for_everyone()
    state = acc.get_state_dict(model)
    if acc.is_main_process:
        export_model(raw,state,args.model,root/"final")
    data.close()
    if ce2 is not None:
        ce2.close()
    if val:
        val.close()
    acc.wait_for_everyone()


if __name__ == "__main__":
    run(arguments())
