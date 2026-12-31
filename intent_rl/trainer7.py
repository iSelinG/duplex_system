"""仅训练话权头。训练器不接收开发集、接管等待或推理配置。"""
import copy
import json
from pathlib import Path

import torch

from .phase5 import calibrate, update
from .train import schedule


def fit(model,bank,n,method,args,*,lr_schedule=None,bc_scale=1.0):
    """每个实验重置初始头和优化器，检查点来自同一条连续训练轨迹。"""
    folder = Path(args.out)/f'{method}-{4*n}'
    folder.mkdir()
    head = copy.deepcopy(model.intent_head).cpu().requires_grad_(True)
    state = copy.deepcopy(model.state_head).cpu()
    opt = torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=0)
    batches = schedule(bank,args.seed)
    coeff = calibrate(method,head,state,batches,args)
    if coeff is None:
        (folder/'SKIPPED').write_text('事件标定梯度不足')
        return None
    # 第九阶段只调附和系数，保持插话与监督系数不变。默认保留历史行为。
    if bc_scale != 1.0:
        coeff = (min(1.0, coeff[0] * bc_scale), coeff[1])
    torch.manual_seed(args.seed)
    with (folder/'log.jsonl').open('w') as log:
        for step in range(args.updates+1):
            if step:
                if (step-1)%n==0:
                    batches = schedule(bank,args.seed+(step-1)//n)
                if lr_schedule is not None:
                    args.lr = lr_schedule(args.profile,step)
                row = update(head,state,batches[(step-1)%n],method,args,opt,coeff,step)
                row['epoch'] = step/n
                print(json.dumps(row,allow_nan=False),file=log,flush=True)
            if step%getattr(args,"save_every",20)==0 or step==args.updates:
                torch.save(head.state_dict(),folder/f'head-{step}.pt')
    return folder
