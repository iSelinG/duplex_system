"""第九阶段主干对照矩阵。按种子和组独立运行，输出供 phase6 --export 读取。"""
import argparse
from pathlib import Path

from .phase6 import run

# 训练范围、主干峰值学习率、历史四态保护系数。
GROUPS = {
    'H': ('head', 0., 0.),
    'N': ('norm', 1e-5, 0.),
    'NK': ('norm', 1e-5, 1.),
    'F': ('mlp', 1e-7, 0.),
    'FK': ('mlp', 1e-7, 1.),
    'T': ('last', 1e-7, 0.),
    'TK': ('last', 1e-7, 1.),
    'TS': ('last', 3e-8, 1.),
    'D': ('last2', 3e-8, 1.),
}


def main():
    """共享相同的训练清单和随机流。一个命令只运行一个独立实验。"""
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('model','root','prior','out'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--group',required=True,choices=GROUPS)
    p.add_argument('--method',required=True,choices=('S1','W4bal'))
    p.add_argument('--seed',type=int,default=42,choices=(42,43,44))
    p.add_argument('--smoke',action='store_true')
    a = p.parse_args()
    a.scope,a.backbone_lr,a.protect = GROUPS[a.group]
    a.depth = {'head':0,'last2':2}.get(a.scope,1)
    a.steps,a.dev,a.index,a.extra = 80,20,None,0
    a.epochs,a.interval,a.updates = 2,40,8 if a.smoke else 160
    a.threshold,a.lr = .8,1e-4
    a.out = str(Path(a.out)/f'{a.group}-{a.method}-{a.seed}')
    run(a)


if __name__=='__main__':
    main()
