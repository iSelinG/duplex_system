"""第九阶段：同一基座和训练清单上单独改变窗口期望奖励的附和权重。"""
import argparse
import math
from pathlib import Path

import torch

from .cohorts import choose
from .features import extract, load_model
from .phase6 import write
from .phase7 import subset
from .trainer7 import fit


def main():
    """固定第八阶段 L0，每组重新载入初始话权头。输出兼容原导出工具。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'root', 'prior', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--smoke', action='store_true')
    a = parser.parse_args()
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=False)
    a.model = str(Path(a.model).resolve())
    a.index, a.steps, a.dev = None, 80, 20
    a.updates, a.save_every = (8 if a.smoke else 1600), 80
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
        for name, scale in [('A1', 1.), ('A15', 1.5), ('A2', 2.)]:
            folder = dest/f'{name}-{seed}'
            folder.mkdir()
            args = argparse.Namespace(**vars(a))
            args.out, args.seed, args.bc_scale = str(folder), seed, scale
            write(folder/'config.json', vars(args))
            if fit(model, bank, 80, 'W4bal', args, bc_scale=scale) is None:
                skipped.append(folder.name)
    write(dest/'skipped.json', skipped)
    if skipped:
        raise SystemExit('存在未完成的标定，检查 skipped.json')
    (dest/'DONE').write_text('训练完成，业务评测须独立执行。')


if __name__ == '__main__':
    main()
