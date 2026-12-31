"""第八阶段只训练和存档，业务评测由服务器正式流式评分器独立完成。"""
import argparse
import math
from pathlib import Path

import torch

from .cohorts import choose
from .features import extract, load_model
from .phase6 import write
from .phase7 import subset
from .trainer7 import fit

# 峰值、终点。前五步预热由原 update 统一处理。
RATES = {'L0': (1e-4, 1e-4), 'L1': (3e-5, 3e-5), 'L2': (1e-4, 1e-5),
         'L3': (1e-4, 1e-6), 'L4': (3e-4, 3e-4)}


def rate(name, step):
    """按完整20轮的绝对步数衰减，冒烟运行也使用相同的前缀。"""
    peak, end = RATES[name]
    progress = max(0, step - 5) / 1595
    if name == 'L3':
        progress = (1 - math.cos(math.pi * progress)) / 2
    return peak + (end - peak) * progress


def main():
    """一次提取同一基座的训练特征，各组独立初始化并保存可导出的头权重。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'root', 'prior', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--smoke', action='store_true')
    a = parser.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=False)
    a.model = str(Path(a.model).resolve())
    a.index, a.steps, a.dev = None, 80, 20
    a.updates = 8 if a.smoke else 1600
    a.offset = math.log(4.)
    torch.set_num_threads(1)
    model = load_model(a.model)
    if sum(p.numel() for p in model.intent_head.parameters()) != 1025:
        raise ValueError('话权头与第八阶段配置不一致')
    a.intent_weight = model.config.soulx_intent['loss_weight']
    rows = [pair for pair in choose(a) if pair[0]['part'] == 'train']
    bank = subset(extract(model, rows, expert=True, lengths=(5,)), 80, 42, None)
    write(root/'events.json', [x['event'] for x in bank])
    skipped = []
    for seed in ([42] if a.smoke else [42, 43, 44]):
        for name, (peak, end) in RATES.items():
            folder = root/f'{name}-{seed}'
            folder.mkdir()
            args = argparse.Namespace(**{**vars(a), 'out': str(folder), 'seed': seed,
                'lr': peak, 'lr_end': end, 'profile': name, 'save_every': 80})
            write(folder/'config.json', vars(args))
            for method in ('S1', 'G4', 'W4bal'):
                if fit(model, bank, 80, method, args, lr_schedule=rate) is None:
                    skipped.append([seed, name, method])
    write(root/'skipped.json', skipped)
    if skipped:
        raise SystemExit('存在未完成的标定，检查 skipped.json')
    (root/'DONE').write_text('仅完成训练，正式业务评测另行执行。')


if __name__ == '__main__':
    main()
