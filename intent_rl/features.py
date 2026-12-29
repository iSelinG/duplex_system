"""一次生成冻结特征。教师历史用于 SFT，未触发分支用于事件目标。"""
import hashlib
import torch
from soulx_swift.data import encode_sequence, row_sequence
from soulx_swift.intent_labels import apply_intent_labels
from soulx_swift.model import SoulXQwen3ForStatePrediction


def load_model(path):
    """只接受已训练的 v2，禁止缺头时静默随机初始化。"""
    model, info = SoulXQwen3ForStatePrediction.from_pretrained(
        path, torch_dtype=torch.float32, output_loading_info=True)
    if info['missing_keys'] or getattr(model.config,'soulx_intent',{}).get('version') != 2:
        raise ValueError(f'需要完整 v2 权重 {info["missing_keys"]}')
    return model.eval().requires_grad_(False).to('cuda' if torch.cuda.is_available() else 'cpu')


def adapt_expert_bc_labels(data):
    """仅用于两份 expert 包。将末尾 B 标记前的连续 N 还原为 BC 监督，输入不变。"""
    labels = data['labels']
    for i in range(4,len(labels),3):
        if labels[i] == 4:
            k = i-3
            while k >= 4 and labels[k] == 1:
                labels[k] = 4
                k -= 3


@torch.no_grad()
def extract(model, rows, *, expert=False, lengths=(5,40), live=False, supervised=False, quiet=False):
    """保留原始网格。先对整行派生标签，再截取同一事件的两个上下文版本。"""
    layout = model.config.soulx_layout
    tokens = layout['state_token_ids']
    seen = set()
    bank = []
    for i,(e,row) in enumerate(rows):
        a,b = e['start'],e['end']
        data = encode_sequence(row_sequence(row),layout,block_loss_mask=row.get('block_loss_mask'))
        if expert:
            adapt_expert_bc_labels(data)
        apply_intent_labels(data,layout,version=2)
        ids = data['input_ids']
        if b > len(ids[4::3]) or -100 in data['labels'][4::3][a-40:b]:
            raise ValueError(f'窗口越界或包含掩码 {e}')
        key = hashlib.sha256(str([ids[2+3*j:4+3*j] for j in range(a-40,b)]).encode()).hexdigest()
        if key in seen:
            raise ValueError('发现重复 VQ 窗口')
        seen.add(key)
        if expert:
            # 仅写入输出清单，供独立留出评测排除改名录音与重复窗口。
            e = dict(e, window_sha256=key, audio_sha256=row.get('audio_sha256'))
        targets = data['intent_targets'][4::3][a:b]
        if int(e['kind']=='BI') not in targets or any(
                v not in (-100,int(e['kind']=='BI')) for v in targets):
            raise ValueError(f'话权标签缺失或冲突，请检查事件边界 {e}')
        item = dict(event=e, target=torch.tensor(targets), state=torch.tensor(data['labels'][4::3][a:b]))
        for length in lengths:
            x = torch.tensor([ids[:2]+ids[2+3*(a-length):2+3*b]],device=model.device)
            # 部分解冻时重新构图。离散历史不求导，固定预测后再做一次可导回放。
            if live:
                replay = x.clone()
            if supervised:
                with torch.set_grad_enabled(live):
                    teacher = model.model(input_ids=x,use_cache=False).last_hidden_state[0,3::3][length:]
                    item[length] = dict(teacher=teacher.cpu())
                continue
            # 预热只使用历史音频和四态贪心预测。事件中始终沿等待分支回放。
            cache = None
            features, positions = [], []
            for j in range(length+b-a):
                chunk = x[:,:4] if j == 0 else torch.cat((prev,x[:,2+3*j:4+3*j]),1)
                out = model.model(input_ids=chunk,past_key_values=cache,use_cache=True)
                cache = out.past_key_values
                h = out.last_hidden_state[0,-1]
                pred = int(model.state_head(h).argmax())
                if j >= length:
                    features.append(h)
                    if pred != 0:
                        positions.append(j-length)
                    if pred == 2:
                        pred = 0  # 尚未取得话权的 C 被拒绝后回灌 idle
                prev = x.new_tensor([[tokens[pred]]])
                if live:
                    replay[0,4+3*j] = tokens[pred]
            with torch.set_grad_enabled(live):
                teacher = model.model(input_ids=x,use_cache=False).last_hidden_state[0,3::3][length:]
                roll = (model.model(input_ids=replay,use_cache=False).last_hidden_state[0,3::3][length:]
                        if live else torch.stack(features))
                item[length] = dict(teacher=teacher.cpu(),roll=roll.cpu(),pos=positions)
        bank.append(item)
        if not quiet and i%20 == 0:
            print('已缓存事件',i+1,flush=True)
    return bank
