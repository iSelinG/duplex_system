"""采样单位为首次触发位置，等价于依次采样等待，直至首次触发。"""
import torch


def sample_loss(logp, rewards, group, trace):
    """同事件多轨迹，保存旧概率与奖励，一批仅更新一次。"""
    ids = torch.multinomial(logp.detach().exp(),group,replacement=True)
    r = rewards[ids]
    adv = (r-r.mean()) / (r.std(unbiased=False)+1e-6)
    trace.update(indices=ids.tolist(),old_logp=logp[ids].detach().tolist(),
                 rewards=r.tolist(),active=bool(r.max()>r.min()))
    return -(adv.detach()*logp[ids]).mean()
