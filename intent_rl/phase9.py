"""第九阶段：同一基座和训练清单上比较训练轮次、后期学习率及附和权重。"""
import argparse
import math
from pathlib import Path

import torch

from .cohorts import choose
from .features import extract, load_model
from .phase6 import write
from .phase7 import subset
from .trainer7 import fit


def arms(long_run):
    """默认保留原三组，长训练额外配对三种方法及两种后期学习率。"""
    original = [('A1', 'W4bal', 1.), ('A15', 'W4bal', 1.5), ('A2', 'W4bal', 2.)]
    if not long_run:
        return original
    controls = [('AS', 'S1', 1.), ('AG', 'G4', 1.)]
    return original + controls + [(name+'cos', method, scale)
                                  for name, method, scale in controls + original[:1]]


def long_lr(profile, step):
    """前五步预热由 update 执行。余弦组从第 1601 步开始降至 1e-5。"""
    if profile == 'constant' or step <= 1600:
        return 1e-4
    progress = min(1., (step-1600)/2400)
    return 1e-5 + 4.5e-5*(1 + math.cos(math.pi*progress))


def main():
    """默认沿用第八阶段 L0，每组重新载入初始话权头。输出兼容原导出工具。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'root', 'prior', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--long', action='store_true', help='运行八组 50 轮对照')
    a = parser.parse_args()
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=False)
    a.model = str(Path(a.model).resolve())
    a.index, a.steps, a.dev = None, 80, 20
    a.updates, a.save_every = (8 if a.smoke else (4000 if a.long else 1600)), 80
    a.offset, a.lr = math.log(4.), 1e-4
    torch.set_num_threads(1)
    model = load_model(a.model)
    if sum(p.numel() for p in model.intent_head.parameters()) != 1025:
        raise ValueError('需使用原四态话权模型')
    a.intent_weight = model.config.soulx_intent['loss_weight']
    rows = [pair for pair in choose(a) if pair[0]['part'] == 'train']
    bank = subset(extract(model, rows, expert=True, lengths=(5,)), 80, 42, None)
    write(dest/'events.json', [x['event'] for x in bank])
    skipped = []
    for seed in ([42] if a.smoke else [42, 43, 44]):
        for name, method, scale in arms(a.long):
            folder = dest/f'{name}-{seed}'
            folder.mkdir()
            args = argparse.Namespace(**vars(a))
            args.out, args.seed, args.bc_scale = str(folder), seed, scale
            args.method = method
            args.profile = 'cosine' if name.endswith('cos') else 'constant'
            write(folder/'config.json', vars(args))
            if fit(model, bank, 80, method, args, lr_schedule=long_lr, bc_scale=scale) is None:
                skipped.append(folder.name)
    write(dest/'skipped.json', skipped)
    if skipped:
        raise SystemExit('存在未完成的标定，检查 skipped.json')
    (dest/'DONE').write_text('训练完成，业务评测须独立执行。')


if __name__ == '__main__':
    main()
