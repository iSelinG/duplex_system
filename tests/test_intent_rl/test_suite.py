"""合成微型四态模型，覆盖从两包筛选到权重导出的本地闭环。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import Qwen3Config
from intent_rl.events import FILES,build,split
from intent_rl.features import SoulXQwen3ForStatePrediction,load_model
from intent_rl.window import distribution
from intent_rl.reward import values,event_loss
from intent_rl import train,export


class TestIntent(unittest.TestCase):
    def test_probabilities(self):
        """首触发概率归一、时延奖励和截断梯度。"""
        z = torch.zeros(3,requires_grad=True)
        self.assertTrue(torch.allclose(distribution(z).exp(),torch.tensor([.5,.25,.125,.125])))
        self.assertEqual(values(False,[0,480]),[1.,.5,-1.])
        event_loss('R4',z,[0,1,2],True,[0,160,320],{}).backward()
        self.assertEqual(z.grad[2],0)
        self.assertGreater(z.grad[0],0)

    def test_pipeline(self):
        """随机小模型只测程序，不用于衡量实际精度。"""
        torch.manual_seed(20)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,
                              num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,
                              head_dim=8,tie_word_embeddings=False)
            cfg.soulx_intent = dict(version=2,loss_weight=1.)
            cfg.soulx_layout = dict(header_token_ids=[1,2],state_token_ids=[3,4,5,6,7],
                                    codebook_size=40,audio_token_ids=list(range(10,50)))
            model = SoulXQwen3ForStatePrediction(cfg)
            model.save_pretrained(root/'base')
            for src,name in enumerate(FILES):
                path = root/name
                path.parent.mkdir(parents=True)
                with path.open('w') as f:
                    for i in range(18):
                        part = 'dev' if i<2 else 'train'
                        sid = next(str(j) for j in range(1000) if split(str(j))==part)
                        bc = i%2==0
                        audio = f'<|audio_{src*18+i}|><|audio_1|>'
                        labels = ['idle']*40+(['backchannel']*2+['idle'] if bc else ['nonidle']*2+['complete'])
                        seq = '<|task_duplex_predict|><|punctuation_off|>'+''.join(
                            audio+'<|user_'+v+'|>' for v in labels)
                        ev = dict(start_block=40,end_block_exclusive=42,agent_speaking=True,
                                  kind='BC' if bc else 'BI')
                        print(json.dumps(dict(sequence=seq,events=[ev],continuous=True,recording_id=sid)),file=f)
            build(root,root/'index')
            with patch.object(sys,'argv',['train','--root',tmp,'--model',str(root/'base'),
                    '--index',str(root/'index'),'--out',str(root/'out'),'--steps','8','--dev','1']):
                train.main()
            for m in train.METHODS:
                self.assertTrue((root/'out'/m/'head-8.pt').exists(),m)
            with patch.object(sys,'argv',['export',str(root/'out/R3/head-8.pt'),str(root/'saved')]):
                export.main()
            self.assertTrue(torch.equal(model.state_head.weight,load_model(root/'saved').state_head.weight))
