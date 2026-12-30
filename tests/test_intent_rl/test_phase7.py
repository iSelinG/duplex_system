"""时序规则、采样梯度与开发集判据。"""
import unittest
import torch
from intent_rl.gates7 import first_distribution,trigger,score,gated_loss
from intent_rl.phase7 import stability,subset


class TestSeven(unittest.TestCase):
    def test_time(self):
        """单块、连续、动态、等待撤销和截止点。"""
        p = [.86,.32,.87,.92]
        self.assertEqual(trigger(p,range(4)),0)
        self.assertEqual(trigger(p,range(4),mode='2'),480)
        self.assertEqual(trigger(p,range(4),mode='dyn'),480)
        self.assertEqual(trigger(p,range(4),wait=160),480)
        self.assertEqual(trigger([.96],[0],mode='dyn'),0)
        self.assertIsNone(trigger([.9,.9,.9],[0,2],mode='2'))
        self.assertEqual([score(d,True) for d in [200,400,600,1000]],[1,.5,0,-.5])

    def test_gradient(self):
        """连续确认的首块概率必须为零，断开的片段不能连计。"""
        z = torch.full((4,),1.5,requires_grad=True)
        for method in ('R2','R3','R4'):
            p = first_distribution(z,[0,1,4,5],method!='R2')
            if method=='R2':
                self.assertEqual(p[0]+p[2],0)
            self.assertAlmostEqual(float(p.sum()),1.,places=5)
            loss = gated_loss(z,[0,1,4,5],[80,240,720,880],False,method,{})
            self.assertTrue(torch.autograd.grad(loss,z)[0].isfinite().all())

    def test_nested(self):
        """四格均衡且逐级包含。"""
        bank = [dict(event=dict(src=s,kind=k,row=i+100*(k=='BI'),recording_id=i))
                for i in range(80) for s in (0,1) for k in ('BC','BI')]
        for q in (None,{(x['event']['src'],x['event']['row']):1 for x in bank}):
            a,b,c = [set(map(id,subset(bank,n,42,q))) for n in (20,40,80)]
            self.assertTrue(a<b<c)

    def test_trend(self):
        """没有足够评测点不能宣布趋稳。"""
        r = dict(latency_ms=[200,400],bc_safe=.9,bi_success=.95,success_600ms=.9,intent_bce=.1)
        self.assertEqual(stability([r]*3),'证据不足')
        self.assertEqual(stability([r]*4),'开发指标与监督损失趋稳')
        self.assertEqual(stability([r]*3+[dict(r,bc_safe=.8)]),'仍有变化或退化')

    def test_live_parity(self):
        """流式与离线在首次取得话权前使用相同输入，覆盖断点、阈值和重置。"""
        from soulx_swift.policy.core import IntentGate
        from itertools import product
        for mode in ('1','2','3','dyn'):
            gate = IntentGate({'version':2}, .8, .8, mode=mode)
            for scores in product((.32,.6,.8,.95),repeat=3):
                for states in ((1,2,3),(1,0,1)):
                    gate.reset()
                    observed = None
                    for j,(state,p) in enumerate(zip(states,scores)):
                        gate._step(state,p,live=True)
                        if gate.triggered:
                            observed = j*160
                            break
                    expected = trigger(scores,[i for i,s in enumerate(states) if s],mode=mode)
                    self.assertEqual(observed,expected)
        gate.reset()
        gate._step(1,.86,live=False)
        gate._step(1,.86,live=True)
        self.assertFalse(gate.triggered)
