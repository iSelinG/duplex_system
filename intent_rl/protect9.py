"""第九阶段主干小步更新。只缓存原模型四态分布，当前模型每次重新前向。"""
import torch
from torch.nn import functional as F

from soulx_swift.data import encode_sequence, row_sequence
from soulx_swift.intent_labels import apply_intent_labels


def select(model, scope):
    """冻结共享层后，仅放开话权头和指定范围。"""
    model.eval().requires_grad_(False)
    model.intent_head.requires_grad_(True)
    last = model.model.layers[-1]
    modules = {
        'head': (),
        'norm': (last.input_layernorm, last.post_attention_layernorm),
        'mlp': (last.mlp,),
        'last': (last,),
        'last2': tuple(model.model.layers[-2:]),
    }
    if scope == 'last2' and len(modules[scope]) != 2:
        raise ValueError('模型不足两层')
    for layer in modules[scope]:
        layer.requires_grad_(True)
    return {k:v for k,v in model.named_parameters() if v.requires_grad}


def state_logits(model, ids):
    """以原始教师状态回灌，第二个音频码所在位置预测当前四态。"""
    h = model.model(input_ids=ids.to(model.device),use_cache=False).last_hidden_state
    return model.state_head(h[0,3::3]).float()


@torch.no_grad()
def reference(model, raw):
    """取事件前40块，保存原模型概率。保护项不引入事件之后的内容。"""
    e, row = raw
    layout = model.config.soulx_layout
    data = encode_sequence(row_sequence(row),layout,block_loss_mask=row.get('block_loss_mask'))
    apply_intent_labels(data,layout,version=2)
    ids = data['input_ids']
    end = 2 + 3*e['start']
    if e['start'] < 40 or -100 in data['labels'][4::3][e['start']-40:e['start']]:
        raise ValueError('保护历史不完整')
    prefix = torch.tensor([ids[:2]+ids[end-120:end]])
    return prefix, state_logits(model,prefix).softmax(-1).cpu()


def preservation(model, batch):
    """原分布到当前分布的 KL，先按块、再按四条样本平均。"""
    losses = []
    for item in batch:
        ids, target = item['reference']
        logits = state_logits(model,ids)
        losses.append(F.kl_div(logits.log_softmax(-1),target.to(logits.device),reduction='batchmean'))
    return torch.stack(losses).mean().cpu()
