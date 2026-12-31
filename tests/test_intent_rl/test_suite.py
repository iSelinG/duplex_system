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
            self.assertTrue(torch.equal(model.state_head.weight,load_model(root/'saved').state_head.weight.cpu()))
            # 使用第二批独立录音测试第五阶段续训，共用一次微型模型构造。
            from intent_rl.phase5 import main,DIRECT,SECOND
            with (root/'prior').open('w') as prior,(root/'extra').open('w') as extra:
                for line in (root/'index').read_text().splitlines():
                    e = json.loads(line)
                    if e['row']<10:
                        print(json.dumps(dict(e,part=split(e['recording_id']))),file=prior)
                    else:
                        e['recording_id'] = next(str(j) for j in range(500,700) if split(str(j))=='train')
                        print(json.dumps(e),file=extra)
            with patch.object(sys,'argv',['phase5','--root',tmp,'--model',str(root/'base'),
                    '--prior',str(root/'prior'),'--index',str(root/'extra'),'--out',str(root/'p5'),
                    '--steps','4','--dev','1']):
                main()
            for name in DIRECT+list(SECOND):
                self.assertTrue((root/'p5'/name/'head-4.pt').exists(),name)
            a = torch.load(root/'p5/S1/head-4.pt',weights_only=True)
            b = torch.load(root/'p5/P2/head-0.pt',weights_only=True)
            self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
            self.assertEqual(len((root/'p5/summary.csv').read_text().splitlines()),95)

            # 第六阶段逐参数检查冻结范围及主干增量的导出，复用同一个合成语料。
            from intent_rl import phase6
            for depth,method in [(0,'S1'),(1,'S1'),(1,'G4')]:
                folder = root/f'p6-{depth}-{method}'
                with patch.object(sys,'argv',['phase6','--root',tmp,'--model',str(root/'base'),
                        '--prior',str(root/'prior'),'--out',str(folder),'--method',method,
                        '--depth',str(depth),'--epochs','2','--steps','4','--dev','1',
                        '--index',str(root/'extra'),'--extra','1']):
                    phase6.main()
                self.assertEqual((folder/'DONE').read_text(),'10')
                records = [json.loads(line) for line in (folder/'summary.jsonl').read_text().splitlines()]
                self.assertEqual(len(records),6)
                self.assertTrue(all(r['success_200ms']<=r['success_600ms']<=r['bi_success'] for r in records))
                saved = folder/'exported'
                with patch.object(sys,'argv',['phase6','--export',str(folder/'delta-10.pt'),'--out',str(saved)]):
                    phase6.main()
                result = load_model(saved).cpu()
                changed = [k for k,v in model.named_parameters() if not torch.equal(v,result.state_dict()[k])]
                self.assertIn('intent_head.weight',changed)
                self.assertEqual(any(k.startswith('model.layers.') for k in changed),bool(depth))
                self.assertTrue(all(k.startswith(('intent_head.','model.layers.0.')) for k in changed))

            # 用四格小清单检查主干保护训练、增量导出和冻结参数。
            from intent_rl import backbone9
            from argparse import Namespace
            for scope,depth in [('norm',1),('mlp',1),('last',1)]:
                dst = root/('scope-'+scope)
                args = Namespace(root=tmp,model=str(root/'base'),prior=str(root/'prior'),
                    out=str(dst),method='W4bal',depth=depth,scope=scope,protect=1.,
                    epochs=1,steps=4,dev=1,index=None,extra=0,threshold=.8,seed=42,
                    lr=.0001,backbone_lr=1e-5,interval=4,updates=2)
                backbone9.run(args)
                saved = phase6.restore(dst/'delta-2.pt').cpu()
                self.assertEqual((dst/'DONE').read_text(),'2')
                self.assertFalse((dst/'summary.jsonl').exists())
                logs = [json.loads(l) for l in (dst/'log.jsonl').read_text().splitlines()]
                self.assertTrue(all('state_kl' in l and l['backbone_grad']>0 for l in logs))
                self.assertTrue(torch.equal(saved.state_head.weight, model.state_head.weight))
                self.assertTrue(torch.equal(saved.model.embed_tokens.weight, model.model.embed_tokens.weight))
                changed = [k for k,v in model.named_parameters()
                           if k.startswith('model.layers.') and not torch.equal(v,saved.state_dict()[k])]
                self.assertTrue(changed)
                if scope!='last':
                    self.assertTrue(all(scope in k for k in changed))

            from intent_rl.phase7 import main as seventh
            with patch.object(sys,'argv',['phase7','--root',tmp,'--model',str(root/'base'),
                    '--prior',str(root/'prior'),'--out',str(root/'seven'),'--steps','4',
                    '--dev','1','--sizes','8','16','--updates','4','--methods','S1','G4','R3']):
                seventh()
            self.assertTrue((root/'seven/S1-8/head-4.pt').exists())
            self.assertTrue((root/'seven/G4-16/matched.jsonl').exists())

            # 只保存增量头，再用另一个输出目录独立评测。
            common = ['phase7','--root',tmp,'--model',str(root/'base'),'--prior',str(root/'prior')]
            with patch.object(sys,'argv',common+['--out',str(root/'train7'),'--train-only',
                    '--steps','4','--dev','1','--sizes','8','--updates','4','--methods','S1']):
                seventh()
            self.assertFalse((root/'train7/S1-8/summary.jsonl').exists())
            with patch.object(sys,'argv',common+['--out',str(root/'eval7'),'--evaluate-run',str(root/'train7')]):
                seventh()
            self.assertEqual((root/'eval7/S1-8/matched.jsonl').read_text(),
                             (root/'seven/S1-8/matched.jsonl').read_text())

            from intent_rl.report7 import collect
            self.assertTrue(all(r['safe_delta_pp']==0 for r in collect(root/'seven') if r['method']=='S1'))

            from intent_rl.holdout import main as check
            with (root/'test').open('w') as f:
                for src in (0,1):
                    path = root/FILES[src]
                    for i,line in enumerate(path.read_text().splitlines()[:2]):
                        sid = next(str(j) for j in range(1000+src*400+i*200,1200+src*400+i*200)
                                   if split(str(j))=='test')
                        with path.open('a') as stream:
                            print(line.replace('audio_1|>', 'audio_39|>'), file=stream)
                        print(json.dumps(dict(recording_id=sid,src=src,row=18+i,kind='BI' if i else 'BC',
                                              start=40,end=42,continuous=True,agent_speaking=True)),file=f)
            cal = root/'cal'
            cal.write_text(''.join(json.dumps(dict(json.loads(l),part='dev'))+'\n'
                                   for l in (root/'test').read_text().splitlines()))
            with patch.object(sys,'argv',['phase7','--root',tmp,'--model',str(root/'base'),
                    '--prior',str(root/'prior'),'--out',str(root/'calrun'),'--steps','4',
                    '--dev','1','--sizes','16','--calibration',str(cal),
                    '--heads',str(root/'seven/S1-8/head-4.pt')]):
                seventh()
            self.assertEqual(len((root/'calrun/selected.jsonl').read_text().splitlines()),8)
            with patch.object(sys,'argv',['holdout','--run',str(root/'p5'),'--index',str(root/'test'),
                                         '--out',str(root/'eval'),'--per-cell','1','--heads','B4/0','S1/4']):
                check()
            self.assertEqual(len((root/'eval/summary.csv').read_text().splitlines()),5)

    def test_depth(self):
        """两层解冻不影响底层、嵌入、末端归一化和四态头。"""
        from intent_rl.phase6 import configure
        cfg = Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,
                          num_hidden_layers=3,num_attention_heads=2,num_key_value_heads=2,
                          head_dim=8,tie_word_embeddings=False)
        cfg.soulx_intent = dict(version=2,loss_weight=1.)
        cfg.soulx_layout = dict(header_token_ids=[1,2],state_token_ids=[3,4,5,6,7],codebook_size=40,audio_token_ids=list(range(10,50)))
        m = SoulXQwen3ForStatePrediction(cfg)
        from intent_rl.protect9 import select
        self.assertEqual(set(select(m,'last2')),set(configure(m,2)))
        self.assertEqual(len(select(m,'head')),2)
        keys = configure(m,2)
        self.assertTrue(all(k.startswith(('intent_head.','model.layers.1.','model.layers.2.')) for k in keys))
        for i in (1,2):
            self.assertTrue(any(k.startswith(f'model.layers.{i}.') for k in keys))
        with self.assertRaises(ValueError):
            configure(m,3)

    def test_decay(self):
        """核对时间单位、漏判成本、概率归一与 expert 标记转换。"""
        from intent_rl.decay import curve,objective
        from intent_rl.features import adapt_expert_bc_labels
        import math
        self.assertAlmostEqual(curve(2,800),.55)
        self.assertAlmostEqual(curve(4,800),math.exp(-1))
        self.assertEqual(curve(1,1500),.5)
        for i in range(7):
            self.assertGreaterEqual(curve(i,320),curve(i,640))
        z = torch.zeros(2,requires_grad=True)
        self.assertAlmostEqual(objective(z,[0,480],False,'W',1,{}).item(),-.375)
        labels = [-100]*17
        labels[4::3] = [0,1,1,4,0]
        adapt_expert_bc_labels({'labels':labels})
        self.assertEqual(labels[4::3],[0,4,4,4,0])
