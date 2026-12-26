"""策略是模型听到当前语音后对五种动作的概率分布，负责采样和回放。"""
import torch
from .reward import score
from .action_projection import binary_logp


@torch.no_grad()
def rollout(model, ids, stop, layout, greedy=False, temperature=1., return_stats=False, stats_window=None, project=False):
    """逐块输入音频并回灌模型选择的状态，返回动作与旧对数概率。评测改取概率最大类。"""
    model.eval()
    device = next(model.parameters()).device
    states = torch.tensor(layout["state_token_ids"],device=device)
    inputs = torch.tensor(ids,device=device)
    history = inputs[:2]
    cache = None
    actions,old = [],[]
    if return_stats:
        probs_sum = torch.zeros(5,device=device)
        entropy_sum = torch.zeros((),device=device)
        step_count = 0
    for b in range(stop):
        # 只读当前两个音频码，跳过原始标签，下一步回灌本次采样动作。
        audio = inputs[2+3*b:4+3*b]
        out = model(input_ids=torch.cat((history,audio))[None],past_key_values=cache,use_cache=True)
        cache = out.past_key_values
        if cache is None:
            raise RuntimeError("rollout requires KV cache")
        logp = (out.logits[0,-1].float()/temperature).log_softmax(-1)
        if return_stats and (stats_window is None or b in stats_window):
            p = logp.exp()
            probs_sum += p
            entropy_sum -= (p*logp).sum()
            step_count += 1
        action = logp.argmax().reshape(1) if greedy else torch.multinomial(logp.exp(),1)
        actions.append(action)
        old.append(binary_logp(logp,action) if project else logp.gather(0,action))
        history = states[action]
    if return_stats:
        denom = max(1, step_count)
        return (torch.cat(actions).tolist(),torch.cat(old).cpu(),
                (probs_sum/denom).cpu(),(entropy_sum/denom).cpu())
    return torch.cat(actions).tolist(),torch.cat(old).cpu()


def replay(model, ids, actions, layout, temperature=1.):
    """用同一条采样历史重算每块的五类对数概率，允许对当前模型反向传播。"""
    states = layout["state_token_ids"]
    seq = ids[:2+3*len(actions)]
    # 状态位在 4、7、10…，预测来自前一位 3、6、9…，只移位一次。
    seq[4::3] = [states[a] for a in actions]
    data = torch.tensor([seq],device=next(model.parameters()).device)
    logits = model(input_ids=data,use_cache=False).logits[0,3::3]
    return (logits.float()/temperature).log_softmax(-1)


def collect(model, ids, event, layout, weights, size=4, temperature=1., diagnose=False, project=False):
    """对同一事件独立采样多次，先评分再算组内优势，返回轨迹组与是否有可用梯度信号。"""
    group = []
    for _ in range(size):
        if diagnose:
            actions,old,probs,entropy = rollout(model,ids,event.stop,layout,temperature=temperature,return_stats=True,project=project)
        else:
            actions,old = rollout(model,ids,event.stop,layout,temperature=temperature,project=project)
        result = score(event,actions,*weights)
        trajectory = dict(project=project,ids=ids, actions=actions, old=old, result=result)
        if diagnose:
            trajectory.update(probs=probs, entropy=entropy)
        group.append(trajectory)
    # 只有窗口似然走单条历史，离散分数仅作诊断，不计算组内优势。
    if size == 1:
        group[0]["adv"] = 0.
        return group, True
    rewards = torch.tensor([t["result"]["reward"] for t in group],dtype=torch.float32)
    # 仅在同一事件内部比较。全组同分时跳过，防止凭空制造梯度。
    std = rewards.std(unbiased=False)
    for t,adv in zip(group,(rewards-rewards.mean())/(std+1e-6)):
        t["adv"] = float(adv)
    return group, bool(std >= 1e-6)
