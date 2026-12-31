"""用真实优化步骤检查第九阶段的权重调整。"""
import json
import unittest
from argparse import Namespace
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from intent_rl.trainer7 import fit


class TestProtection(unittest.TestCase):
    def test_scale(self):
        """仅放大附和项，保留上限和原始插话系数。"""
        model = Namespace(intent_head=torch.nn.Linear(2,1), state_head=torch.nn.Linear(2,4))
        bank = [dict(event=dict(part='train',src=s,kind=k,start=0),
                     target=torch.tensor([0,1]), state=torch.tensor([1,1]))
                     for s in (0,1) for k in ('BI','BC')]
        for x in bank:
            x[5] = dict(pos=[0,1], roll=torch.ones(2,2), teacher=torch.ones(2,2))
        for factor, expected in [(1.,.6),(1.5,.9),(2.,1.)]:
            with TemporaryDirectory() as tmp, patch('intent_rl.trainer7.calibrate',return_value=(.6,.1)):
                args = Namespace(out=tmp,lr=.0001,seed=42,updates=1,offset=1.386,intent_weight=1.)
                folder = fit(model,bank,1,'W4bal',args,bc_scale=factor)
                row = json.loads((folder/'log.jsonl').read_text())
                self.assertAlmostEqual(row['beta_bc'],expected)
                self.assertEqual(row['beta_bi'],.1)
                self.assertTrue((folder/'head-1.pt').exists())

    def test_long_controls(self):
        """检查原三组不变，三对长训练只改变后期学习率。"""
        from intent_rl.phase9 import arms, long_lr
        self.assertEqual(arms(False), arms(True)[:3])
        configs = {name:(method, scale) for name, method, scale in arms(True)}
        self.assertEqual(len(configs), 8)
        for name, method in [('AS','S1'), ('AG','G4'), ('A1','W4bal')]:
            self.assertEqual(configs[name], (method, 1.))
            self.assertEqual(configs[name+'cos'], configs[name])
        rates = [long_lr('cosine', i) for i in range(1,4001)]
        self.assertEqual(rates[:1600], [1e-4]*1600)
        self.assertTrue(all(a>b for a,b in zip(rates[1599:],rates[1600:])))
        self.assertAlmostEqual(rates[-1], 1e-5)
        self.assertEqual(long_lr('constant', 4000), 1e-4)
