"""不依赖 GPU 和 torch 的小规模对照检查。"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from soulx_rl.pilot import schedule, build
from soulx_rl.events import Event
from soulx_rl.reward import score


class PilotTest(unittest.TestCase):
    def test_matrix(self):
        """使用真实偏移模拟全部实验组，验证配额、排重、配对及无放回。"""
        import sqlite3
        from soulx_rl.pilot import SCENES, EXPERIMENTS
        db = sqlite3.connect(":memory:")
        db.execute("create table meta(id text primary key,body text)")
        with tempfile.TemporaryDirectory() as folder:
            def data(name, pairs):
                """建立不含声学特征的模拟索引。"""
                path = Path(folder)/name
                offsets,bc,bi = [],[],[]
                with path.open("wb") as f:
                    for i,(h,k) in enumerate(pairs):
                        offsets.append(f.tell())
                        if k=="barge-in":
                            bi.append(f.tell()*1024)
                        if k=="backchannel":
                            bc.append(f.tell()*1024)
                        f.write((json.dumps(dict(id=str(i),audio_sha256=str(h),screening=dict(state=k)))+"\n").encode())
                return SimpleNamespace(path=path,rows=offsets,pool={"BC":bc,"BI":bi},db=db)
            train = data("train",[(i,SCENES[i%10 if i%10<4 else 0]) for i in range(20000)]+[(0,"complete")])
            val = data("val",[(1,"incomplete")])
            plans = {}
            for exp in EXPERIMENTS:
                args = SimpleNamespace(pilot=exp,seed=42,ce_batch=128,rounds=40,rl_interval=4)
                ce,events,info = build(train,val,args)
                self.assertEqual(info["excluded"],2)
                self.assertNotIn(train.rows[1],ce)
                self.assertEqual(len(set(ce)),5120)
                self.assertFalse(set(ce).intersection(k//1024 for k in events))
                used = []
                for step in range(1,41):
                    batch,keys = schedule(ce,events,args,step)
                    self.assertEqual(len(batch),128)
                    self.assertEqual(len(keys),4 if step%4==0 and exp.startswith("R") else 0)
                    used.extend(keys)
                plans[exp] = (ce,used)
            from soulx_rl.pilot import PAIRED
            for name in PAIRED:
                ce,used = plans[name]
                self.assertEqual(ce,plans["S0"][0])
                self.assertEqual(used,plans["R-PAIR"][1])
                self.assertEqual(len(set(used)),40)
                self.assertFalse(set(ce).intersection(k//1024 for k in used))
                for k in ("BI","BC"):
                    self.assertEqual(len(set(used).intersection(train.pool[k])),20)
            self.assertEqual(len(set(plans["R1-V1"][1])),40)
            for v in ("V1","V2"):
                self.assertEqual(plans["S0"][0],plans["R1-"+v][0])
                self.assertEqual(plans["S1"][0],plans["R2-"+v][0])
                self.assertEqual(plans["R1-V1"][1],plans["R2-"+v][1])
            self.assertEqual(len(set(plans["S1"][0]).intersection(k//1024 for k in train.pool["BC"])),1024)
        db.close()

    def test_quota(self):
        """非整除时仍保持总数，BI 和 I 两组配额不动。"""
        from soulx_rl.pilot import quotas, SCENES
        counts = dict(zip(SCENES,[300371,82938,54527,2063]))
        a,b = (quotas(counts,5120,flag) for flag in (False,True))
        self.assertEqual(sum(a.values()),sum(b.values()))
        self.assertEqual(a["incomplete"],b["incomplete"])
        self.assertEqual(a["barge-in"],b["barge-in"])

    def test_reward(self):
        """V2 只附加识别比例，旧版复合惩罚保持原值。"""
        e = Event("BC",(0,1),0,(0,1))
        self.assertEqual(score(e,[4,1],.5,0,True)["reward"],-2.75)
        self.assertEqual(score(e,[4,1])["reward"],-2.75)
        self.assertEqual(score(e,[4,2],.5,0,True)["reward"],1.25)
        self.assertEqual(score(e,[4,2])["reward"],-.5)
