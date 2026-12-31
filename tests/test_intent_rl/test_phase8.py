"""学习率终点、训练前缀和每轮存档测试。"""
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from intent_rl.phase8 import RATES, rate
from intent_rl.trainer7 import fit


class EpochTest(unittest.TestCase):
    def test_rate(self):
        for name, (peak, end) in RATES.items():
            values = [rate(name, i) for i in range(1,1601)]
            self.assertEqual(values[:5], [peak]*5)
            self.assertAlmostEqual(values[-1], end)
            self.assertEqual(values, sorted(values, reverse=True))

    def test_checkpoint(self):
        model = Namespace(intent_head=torch.nn.Linear(2,1), state_head=torch.nn.Linear(2,4))
        with TemporaryDirectory() as tmp, patch('intent_rl.trainer7.schedule',return_value=[None]*80), \
                patch('intent_rl.trainer7.update', return_value={}) as update:
            args = Namespace(out=tmp, seed=42, lr=1e-4, profile='L3', updates=1600, save_every=80)
            folder = fit(model, [], 80, 'S1', args, lr_schedule=rate)
            self.assertEqual(update.call_count,1600)
            self.assertAlmostEqual(args.lr,1e-6)
            self.assertEqual(set(Path(folder).glob('*.pt')),
                             {folder/f'head-{80*i}.pt' for i in range(21)})
