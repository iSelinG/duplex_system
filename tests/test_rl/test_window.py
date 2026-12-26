"""检查窗口事件的边界、概率、梯度和投影。"""
import unittest
import torch
from soulx_rl.action_projection import binary_logp
from soulx_rl.first_trigger import credit_positions
from soulx_rl.window_likelihood import window_loss
from soulx_rl.events import Event


class TestWindow(unittest.TestCase):
    def test_probability(self):
        """两个 N 概率分别为 0.2 和 0.5，三种正确事件概率可直接手算。"""
        logs = torch.tensor([[.2]*5,[.1,.5,.1,.1,.2]]).log()
        for e,p in [(Event("BC",(0,1),0),.4),(Event("BI",(0,1),0),.6),
                    (Event("BI",(0,1),0,times=(49,50)),.4)]:
            self.assertAlmostEqual(float((-window_loss(logs,e)).exp()),p,places=6)
        torch.testing.assert_close(binary_logp(logs,torch.tensor([0,1])).exp(),torch.tensor([.8,.5]))
        self.assertEqual(credit_positions(e,dict(first=0)),[0])
        self.assertEqual(credit_positions(e,dict(first=None)),[0,1])

    def test_gradient(self):
        """极端错误仍有正确方向的梯度，窗外位置梯度为零。"""
        for kind,z,sign in [("BC",100,1),("BI",-100,-1)]:
            x = torch.zeros(3,5)
            x[:,1] = z
            x.requires_grad_()
            loss = window_loss(x.log_softmax(-1),Event(kind,(1,2),1))
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(x.grad).all())
            self.assertTrue((x.grad[1:,1]*sign>0).all())
            self.assertEqual(float(x.grad[0].norm()),0.)
