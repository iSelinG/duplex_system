import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config
from soulx_swift.model import SoulXQwen3ForStatePrediction as Model
from soulx_swift.data import HEADER, STATE_TOKENS
from soulx_rl.events import Event, extract
from soulx_rl.reward import score
from soulx_rl.policy import rollout, replay
from soulx_rl.train import arguments, run
from unittest.mock import patch

LAYOUT = dict(header_token_ids=[1,2],state_token_ids=[5,6,3,4,7],
              codebook_size=4,audio_token_ids=[8,9,10,11])


def tiny():
    """创建随机初始化的微型五态 Qwen3，用于离线验证训练闭环。"""
    return Model(Qwen3Config(vocab_size=16,hidden_size=16,intermediate_size=32,
                 num_attention_heads=2,num_key_value_heads=1,head_dim=8,num_hidden_layers=1,
                 soulx_layout=LAYOUT))


class TestRL(unittest.TestCase):
    def test_rewards(self):
        """核对四场景的奖励、短尾分支与时间区间的等号归属。"""
        e = Event("BC",(0,1,2),0,(0,1,2))
        self.assertEqual([score(e,a)["reward"] for a in [[4]*3,[0]*3,[1,4,4],[1]*3]],[2,1,-2.5,-3.5])
        e = next(extract([1,1,3,0,0,1,2],{}))
        i = list(extract([1,1,3,0,0,1,2],{}))[1]
        self.assertEqual(score(i,[1,1,3,2,0])["reward"],-2.5)
        self.assertEqual(score(i,[1,1,3,0,0])["reward"],1.5)
        self.assertTrue(e.short)
        self.assertEqual(score(e,[1,1,3,0,0,1,2])["reward"],1)
        for delta,expected in [(-151,-3),(-150,1.5),(0,2),(160,2),(320,1.8),(600,1.2),(601,0),(800,0),(801,-1)]:
            e = Event("C",(0,1),-1,times=(1000+delta,1900),gold_ms=1000)
            self.assertEqual(score(e,[2,2])["reward"],expected)
            self.assertEqual(score(e,[0,0])["reward"],-2)
        for delta,expected in [(49,-3),(50,2),(120,2),(200,1.6),(400,1),(500,.5)]:
            e = Event("BI",(0,1),-1,(0,1),times=(delta,500),end_ms=500)
            self.assertEqual(score(e,[1,1])["reward"],expected)

    def test_timed_windows(self):
        """验证真实时间下的首次触发、附和误打断和停顿保护区间。"""
        meta = dict(duration_ms=800, decision_ms=[100,200,300,400,500],
                    rl_events=[dict(kind="BI",start_ms=100,end_ms=500,gold_ms=150),
                               dict(kind="BC",start_ms=300,end_ms=400),
                               dict(kind="I",start_ms=100,end_ms=500,pause_ms=200,resume_ms=300)])
        bi,bc,i = extract([0,1,4,4,1],meta)
        self.assertEqual(score(bi,[0,1,4,4,1])["reward"],2)
        self.assertEqual(score(bi,[1,1,4,4,1])["reward"],-3)
        self.assertEqual(score(bc,[1,1,4,4,1])["reward"],2)
        self.assertEqual(score(bc,[1,1,4,1,1])["E"],-3)
        self.assertEqual(score(i,[0,2,2,0,0])["E"],-3)
        self.assertEqual(score(i,[0,0,2,0,0])["E"],-2)

    def test_manifest(self):
        """检查上游插话身份能按样本 ID 正确关联。"""
        from soulx_rl.data import Dataset
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            clip = dict(id="a",messages=[dict(role="assistant",content="".join(HEADER)+
                        "<|audio_0|><|audio_1|>"+STATE_TOKENS[1])],block_count=1,block_loss_mask=[1])
            (root/"data").write_text(json.dumps(clip))
            (root/"meta").write_text(json.dumps(dict(id="a",screening=dict(state="barge-in"))))
            data = Dataset(root/"data",root/"meta",LAYOUT)
            self.assertEqual(len(data.pool["BI"]),1)
            self.assertEqual(data.get(0)[2].mode,"block_proxy")
            data.close()

    def test_replay(self):
        """比较逐块 KV 采样与整段回放概率，并验证修改原始标签不影响回放。"""
        model = tiny()
        ids = [1,2]+[8,9,4]*5
        actions,old = rollout(model,ids,5,LAYOUT)
        logs = replay(model,ids,actions,LAYOUT)
        torch.testing.assert_close(old,logs[range(5),actions],atol=1e-5,rtol=1e-5)
        ids[4::3] = [7]*5
        torch.testing.assert_close(logs,replay(model,ids,actions,LAYOUT))

    def test_padded_ce(self):
        """原生右填充的 CE 与单条回放在类别移位和整步分母上保持一致。"""
        from soulx_rl.pilot import micro_loss
        from soulx_rl.loss import supervised_loss
        model = tiny().eval()
        rows = [("a",[1,2,8,9,6],[1]),("b",[1,2,8,9,7,8,9,3],[4,2])]
        expected = sum(supervised_loss(model,x,y,LAYOUT)*len(y)/3 for _,x,y in rows)
        torch.testing.assert_close(micro_loss(model,rows,3,"cpu"),expected,atol=1e-5,rtol=1e-5)

    def test_pilot_inactive(self):
        """强制整组同分，确认仍执行 CE 更新且和 S0 完全对齐。"""
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tiny().save_pretrained(root)
            for split in ("train","val"):
                with (root/split).open("w") as f:
                    for i in range(50):
                        j = i % 5
                        y = [[1,2],[1]*12+[2],[1,3,0,1],[4,4],[1,1]][j]
                        content = "".join(HEADER)+"".join("<|audio_0|><|audio_1|>"+STATE_TOKENS[b] for b in y)
                        f.write(json.dumps(dict(id=split+str(i),audio_sha256=split+str(i),
                            sequence=content,block_count=len(y),
                            screening=dict(state=["complete","complete","incomplete","backchannel","barge-in"][j])))+"\n")
            for exp in ("S0","R1-V1"):
                with patch("sys.argv",["train","--model",folder,"--data",str(root/"train"),
                            "--out",str(root/exp),"--rounds","1","--cpu","--val",str(root/"val"),
                            "--pilot",exp,"--ce-batch","16","--rl-interval","1"]), patch(
                                "soulx_rl.train.collect",return_value=([],False)) as collect_mock:
                    run(arguments())
                    self.assertEqual(collect_mock.call_count,4 if exp=="R1-V1" else 0)
                report = json.loads((root/exp/"metrics.jsonl").read_text())
                self.assertEqual(report["updates"],1)
                self.assertFalse(report["rl_applied"])
                self.assertGreater(report["grad_norm"],0)
            a,b = [Model.from_pretrained(root/exp/"final") for exp in ("S0","R1-V1")]
            torch.testing.assert_close(a.state_head.weight,b.state_head.weight)

    def test_train(self):
        """验证不同消融实验、全参更新、断点重载和连续训练逐参数一致。"""
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = tiny()
            model.save_pretrained(root)
            with (root/"data").open("w") as f:
                for i,y in enumerate([[1,2,0,0,0,0,0],[1,3,0,1],[4,4,4],[1,1,1]]):
                    content = "".join(HEADER)+"".join("<|audio_0|><|audio_1|>"+STATE_TOKENS[b] for b in y)
                    f.write(json.dumps(dict(id=str(i),sequence=content,
                            screening=dict(state="barge-in" if i==3 else "")))+"\n")
            with patch("sys.argv",["train","--model",folder,"--data",str(root/"data"),
                        "--out",str(root/"run"),"--rounds","1","--cpu","--val",str(root/"data")]):
                args = arguments()
                run(args)
            trained = Model.from_pretrained(root/"run/final")
            self.assertFalse(torch.equal(model.state_head.weight,trained.state_head.weight))
            self.assertFalse(torch.equal(model.model.embed_tokens.weight,trained.model.embed_tokens.weight))
            report = json.loads((root/"run/metrics.jsonl").read_text())
            self.assertEqual(report["updates"],2)
            self.assertEqual(len(report["dev"]),4)
            for exp in ("J0","J2","J3","S-BC","B0"):
                args.experiment = exp
                args.out = str(root/exp)
                run(args)
            args.experiment = "J1"
            args.out = str(root/"full")
            args.rounds = 2
            args.save_every = 1
            run(args)
            expected = Model.from_pretrained(root/"full/final")
            args.resume = str(root/"full/state-1")
            args.out = str(root/"restarted")
            run(args)
            actual = Model.from_pretrained(root/"restarted/final")
            for a,b in zip(actual.parameters(),expected.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)


if __name__ == "__main__":
    unittest.main()


def test_swift_native_io(tmp_path):
    """复用 Swift 集成测试的分词器、模型和消息格式，从 shell 启动并验证导出可重载。"""
    import os
    import sys
    import subprocess
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from test_swift_woasr import tiny_config, tiny_tokenizer, sequence
    from transformers import PreTrainedTokenizerFast
    from soulx_rl.data import encode
    from soulx_swift.data import encode_sequence

    initial = tmp_path / "checkpoint-2"
    cfg = tiny_config()
    cfg.use_cache = False
    Model(cfg).save_pretrained(initial)
    tiny_tokenizer().save_pretrained(initial)
    (initial / "soulx_export.json").write_text('{"source":"swift"}')
    data = tmp_path / "train.jsonl"
    with data.open("w") as stream:
        for states in ([1,2,0,0,0,0,0], [1,3,0,1], [4,4], [1,1,1]):
            content = sequence(states)
            row = {"messages":[{"role":"assistant","content":content}]}
            if states == [1,1,1]:
                row["screening"] = {"state":"barge-in"}
            ids, labels = encode(row, cfg.soulx_layout)
            expected = encode_sequence(content, cfg.soulx_layout)
            assert ids == expected["input_ids"] and labels == expected["labels"][4::3]
            stream.write(json.dumps(row)+"\n")
    output = tmp_path / "out"
    env = dict(os.environ, PATH=str(Path(sys.executable).parent)+":"+os.environ["PATH"],
               MODEL=str(initial), TRAIN_DATA=str(data), VAL_DATA=str(data), OUTPUT_DIR=str(output),
               GROUP_SIZE="3", SCENE_COUNTS="1,1,1,1", ROUNDS="1", UPDATE_EPOCHS="1",
               OMP_NUM_THREADS="1", TEMPERATURE="0.75", LEARNING_RATE="0.000003", TRACE="1",
               DEEPSPEED="none", NPROC_PER_NODE="1", NNODES="1", EXP="J1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(["bash","launch_rl.sh","--cpu"],env=env,check=True,cwd=Path(__file__).resolve().parents[2])
    resolved = json.loads((output/"config.json").read_text())
    assert resolved["accumulation"] == 12 and resolved["lr"] == 3e-6
    assert len((output/"trace-0.jsonl").read_text().splitlines()) == 12
    assert json.loads((output/"metrics.jsonl").read_text())["updates"] == 1
    final = output/"final"
    assert (final/"soulx_export.json").read_bytes() == (initial/"soulx_export.json").read_bytes()
    assert PreTrainedTokenizerFast.from_pretrained(final).get_vocab() == tiny_tokenizer().get_vocab()
    assert Model.from_pretrained(final).config.soulx_layout == cfg.soulx_layout


def test_temperature_consistency():
    """非默认温度下，采样和回放仍应给相同动作相同概率。"""
    model = tiny()
    ids = [1,2]+[8,9,4]*5
    actions, old = rollout(model,ids,5,LAYOUT,temperature=.65)
    logs = replay(model,ids,actions,LAYOUT,temperature=.65)
    torch.testing.assert_close(old,logs[range(5),actions],atol=1e-5,rtol=1e-5)


def test_paired_training(tmp_path):
    """微型模型实跑四个入口，验证采样一致性、计时、梯度以及 checkpoint 重载。"""
    from soulx_rl.pilot import PAIRED
    torch.set_num_threads(1)
    torch.manual_seed(42)
    tiny().save_pretrained(tmp_path)
    for split in ("train","val"):
        with (tmp_path/split).open("w") as stream:
            for i in range(20 if split=="train" else 1):
                for k,y in [("complete",[1,2]),("incomplete",[1,3,0,1]),
                            ("backchannel",[4,4]),("barge-in",[1,1])]:
                    uid = f"{split}-{k}-{i}"
                    content = "".join(HEADER)+"".join("<|audio_0|><|audio_1|>"+STATE_TOKENS[b] for b in y)
                    stream.write(json.dumps(dict(id=uid,audio_sha256=uid,sequence=content,
                                                 screening=dict(state=k)))+"\n")
    orders = []
    for exp in PAIRED:
        root = tmp_path/exp
        with patch("sys.argv",["train","--model",str(tmp_path),"--data",str(tmp_path/"train"),
                   "--val",str(tmp_path/"val"),"--out",str(root),"--pilot",exp,"--rounds","2",
                   "--ce-batch","8","--rl-interval","1","--cpu","--trace"]):
            run(arguments())
        rows = [json.loads(line) for line in (root/"metrics.jsonl").read_text().splitlines()]
        orders.append([(r["ce_ids"],r["rl_ids"]) for r in rows])
        assert rows[-1]["eval_seconds"] > 0 and rows[-1]["updates"] == 2
        assert all(r["BC/groups"] == r["BI/groups"] == 2 for r in rows)
        assert any(r["head_weighted_rl_norm"] > 0 for r in rows)
        assert len((root/"trace-0.jsonl").read_text().splitlines()) == (8 if exp=="R-WL" else 32)
        assert torch.isfinite(Model.from_pretrained(root/"final").state_head.weight).all()
    assert all(order == orders[0] for order in orders)


def test_projection_replay():
    """非 N 的旧概率和回放概率都必须合并四类，验证单次更新前比值为 1。"""
    from soulx_rl.action_projection import binary_logp
    model = tiny()
    ids = [1,2]+[8,9,4]*8
    actions, old = rollout(model,ids,8,LAYOUT,temperature=.8,project=True)
    logs = replay(model,ids,actions,LAYOUT,temperature=.8)
    torch.testing.assert_close(old,binary_logp(logs,torch.tensor(actions)),atol=1e-5,rtol=1e-5)
