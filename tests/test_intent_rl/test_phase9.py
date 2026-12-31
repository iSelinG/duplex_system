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
