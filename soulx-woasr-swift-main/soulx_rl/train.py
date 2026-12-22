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
from .events import KINDS
from .data import Dataset
from .evaluation import evaluate
from .policy import collect, replay
from .loss import grpo_loss, supervised_loss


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
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup-ratio", type=float, default=.05)
    p.add_argument("--max-grad-norm", type=float, default=1.)
    p.add_argument("--max-length", type=int, default=640)
    p.add_argument("--attn-impl", choices=["sdpa","eager","flash_attention_2"], default="sdpa")
    args = p.parse_args()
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


def run(args):
    """从索引、采样、组内评分到参数更新和导出。B0 只评测，index-only 只扫描数据。"""
    exp = args.experiment
    counts = args.scene_counts
    weights = (args.semantic_weight,args.time_weight)
    alpha = args.sft_alpha
    # 事件组不可跨卡拆分。向上取整，为每张卡安排相同次数的反向传播。
    world = int(os.environ.get("WORLD_SIZE",1))
    slots = args.group_size*math.ceil(sum(counts)/world)
    steps = slots+int(alpha>0)
    acc = Accelerator(cpu=args.cpu,gradient_accumulation_steps=steps,
                      mixed_precision="no" if args.cpu else "bf16")
    if world != acc.num_processes:
        raise ValueError("WORLD_SIZE mismatch")
    ds = acc.state.deepspeed_plugin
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
    acc.print("GRPO", dict(counts=counts, group_size=args.group_size, epochs=args.update_epochs,
                          accumulation=steps, semantic=weights[0], temporal=weights[1], ce=alpha))
    data = Dataset(args.data,args.manifest,layout,args.max_length)
    acc.print("window types", dict(data.modes))
    acc.print("events", {k:len(v) for k,v in data.pool.items()})
    if not sum(map(len,data.pool.values())):
        raise ValueError("No scorable events")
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
    data.sample(args.seed,counts)
    val = Dataset(args.val,args.val_manifest or args.manifest,layout,args.max_length) if args.val and acc.is_main_process else None
    # 全参更新，冻结的 SFT 只用于参考分布，不参与反向传播。
    model = load_model(args.model,torch.float32,args.attn_impl)
    model.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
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
        keys = data.sample(args.seed+rnd,counts)
        batch = []
        stats = Counter()
        for key in keys[acc.process_index::world]:
            name,ids,event = data.get(key)
            group,active = collect(raw,ids,event,layout,weights,args.group_size,args.temperature)
            stats[event.kind+"/groups"] += 1
            stats[event.kind+"/active"] += int(active)
            for t in group:
                for field in ("E","S","L","reward"):
                    stats[event.kind+"/"+field] += t["result"][field]/args.group_size
                if args.trace:
                    with (root/f"trace-{acc.process_index}.jsonl").open("a") as f:
                        f.write(json.dumps(dict(id=name,event=key%1024,round=rnd,actions=t["actions"],
                                                advantage=t["adv"],**t["result"]))+"\n")
                if active:
                    with torch.no_grad():
                        t["ref"] = replay(ref,ids,t["actions"],layout,args.temperature).cpu()
                    batch.append(t)
        total = int(acc.reduce(torch.tensor(len(batch),device=acc.device),reduction="sum").item())
        if total:
            # 第二阶段：同分组不更新。缺少的轨迹以零损失补齐，保持各卡同步。
            if len(batch)<slots:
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
                for j in range(steps):
                    with acc.accumulate(model):
                        if j == slots:
                            ids,y = data.supervised(args.seed+updates*world+acc.process_index)
                            ce = supervised_loss(model,ids,y,layout)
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
        names = [k+"/"+v for k in KINDS for v in ("groups","active","E","S","L","reward")]+["policy","kl","ce"]
        values = acc.reduce(torch.tensor([stats[k] for k in names],device=acc.device,dtype=torch.float32),reduction="sum")
        record = dict(zip(names,values.tolist()))
        for k in KINDS:
            for field in ("E","S","L","reward"):
                record[k+"/"+field] /= max(1,record[k+"/groups"])
        record.update(round=rnd,updates=updates,valid_groups=total//args.group_size,
                      total_loss=record["policy"]+args.kl_beta*record["kl"]+alpha*record["ce"],
                      lr=opt.param_groups[0]["lr"])
        if acc.is_main_process:
            if val and (rnd%args.eval_every==0 or rnd==args.rounds):
                record["dev"] = evaluate(raw,val,root/f"dev-{rnd}.jsonl")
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
        raw.save_pretrained(root/"final",state_dict=state)
        # 与 Swift 插件的 additional_saved_files 对齐，同时保留分词器及音频映射。
        for pattern in ("soulx_export.json","tokenizer*","special_tokens_map.json","vocab.json","merges.txt","added_tokens.json"):
            for path in Path(args.model).glob(pattern):
                if path.is_file():
                    shutil.copy2(path,root/"final"/path.name)
    data.close()
    if val:
        val.close()
    acc.wait_for_everyone()


if __name__ == "__main__":
    run(arguments())
