#!/usr/bin/env python3
"""Generate metrics.json and experiment_report.md from an RL experiment directory.

Usage: python scripts/experiment_report.py outputs_rl/D0 [outputs_rl/D1 ...]

Reads config.json, metrics.jsonl and all dev-*.jsonl in each directory. Writes
metrics.json (summary of the latest dev evaluation) and experiment_report.md.
Existing artifacts are never modified.
"""
import hashlib
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soulx_rl.evaluation import summarize  # noqa: E402


def read_rows(path):
    return [json.loads(line) for line in open(path)]


def grouped(path):
    groups = defaultdict(list)
    for row in read_rows(path):
        name = f"{row['kind']}/{row['mode']}" + ("/short" if row["short"] else "")
        groups[name].append(row)
    return {name: summarize(rows) for name, rows in groups.items()}


def fmt_ts(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def fmt_pct(part, total):
    return f"{100 * part / total:.2f}% ({part}/{total})"


def dev_table(metrics):
    short = metrics["C/block_proxy/short"]
    normal = metrics["C/block_proxy"]
    inc = metrics["I/block_proxy"]
    bc = metrics["BC/block_proxy"]
    bi = metrics["BI/block_proxy"]
    sn = short["n"]
    sc = short["counts"]
    nn = normal["n"]
    nc = normal["counts"]
    return [
        "| 指标 | 结果 |",
        "|---|---|",
        f"| complete/short early | {fmt_pct(sc.get('early', 0), sn)} |",
        f"| complete/short short | {sc.get('short', 0)}/{sn} |",
        f"| complete/normal timely (600ms) | {nc.get('timely', 0)}/{nn} |",
        f"| complete/normal miss | {nc.get('missing', 0)}/{nn} |",
        f"| complete/normal early | {nc.get('early', 0)}/{nn} |",
        f"| incomplete interrupt | {fmt_pct(inc['counts'].get('pause', 0) + inc['counts'].get('speech', 0), inc['n'])} = {100 * inc['interrupt']:.2f}% |",
        f"| incomplete pause / speech / safe | {inc['counts'].get('pause', 0)} / {inc['counts'].get('speech', 0)} / {inc['counts'].get('safe', 0)} |",
        f"| backchannel interrupt | {fmt_pct(bc['counts'].get('interrupt', 0), bc['n'])} = {100 * bc['interrupt']:.2f}% |",
        f"| backchannel recognition | {bc['recognition']:.4f} |",
        f"| backchannel idle | {bc['idle']:.4f} |",
        f"| barge-in success | {fmt_pct(bi['counts'].get('hit', 0), bi['n'])} = {100 * bi['success']:.2f}% |",
    ]


def paired_rows(base_path, new_path):
    base = {(r["kind"], r["id"], r["event"]): r for r in read_rows(base_path)}
    new = {(r["kind"], r["id"], r["event"]): r for r in read_rows(new_path)}
    if set(base) != set(new):
        return None
    out = {}
    for kind in ("C", "I", "BC", "BI"):
        keys = [k for k in base if k[0] == kind]
        transitions = Counter((base[k]["outcome"], new[k]["outcome"]) for k in keys)
        deltas = [new[k]["reward"] - base[k]["reward"] for k in keys]
        out[kind] = {
            "n": len(keys),
            "transitions": {f"{a}->{b}": v for (a, b), v in sorted(transitions.items())},
            "reward_delta_mean": st.mean(deltas),
            "improved": sum(d > 1e-9 for d in deltas),
            "worsened": sum(d < -1e-9 for d in deltas),
            "same": sum(abs(d) <= 1e-9 for d in deltas),
        }
    return out


def paired_section(label, pairs):
    if pairs is None:
        return [f"- {label}：事件集合不一致，无法配对。"]
    lines = [f"**{label}**", "", "| 场景 | n | outcome 转移 | reward 改善/退化/不变 | reward 平均差 |", "|---|---:|---|---:|---:|"]
    for kind in ("C", "I", "BC", "BI"):
        p = pairs[kind]
        trans = ", ".join(f"{k}:{v}" for k, v in p["transitions"].items())
        lines.append(f"| {kind} | {p['n']} | {trans} | {p['improved']}/{p['worsened']}/{p['same']} | {p['reward_delta_mean']:+.4f} |")
    return lines + [""]


def report_dir(out_dir):
    out = Path(out_dir).resolve()
    config = json.load(open(out / "config.json"))
    metric_rows = read_rows(out / "metrics.jsonl")
    dev_files = sorted(out.glob("dev-*.jsonl"), key=lambda p: int(p.stem.split("-")[1]))
    if not dev_files:
        raise SystemExit(f"{out}: no dev-*.jsonl")
    latest_dev = dev_files[-1]
    latest_metrics = grouped(latest_dev)
    json.dump(latest_metrics, open(out / "metrics.json", "w"), indent=2, ensure_ascii=False)

    code_digest = hashlib.sha256()
    for p in sorted((ROOT / "soulx_rl").glob("*.py")):
        code_digest.update(p.read_bytes())
    start = fmt_ts((out / "config.json").stat().st_mtime)
    end = fmt_ts(latest_dev.stat().st_mtime)

    def col(key):
        return [r[key] for r in metric_rows if isinstance(r.get(key), (int, float))]

    scene_names = {"C": "complete", "I": "incomplete", "BC": "backchannel", "BI": "barge-in"}
    total_groups = sum(config["scene_counts"])

    lines = [
        f"# {out.name} 实验报告",
        "",
        f"- 生成时间：{fmt_ts(datetime.now().timestamp())}",
        f"- 开始（config.json mtime）：{start}；最后一个 dev 文件 mtime：{end}",
        f"- 代码版本：soulx_rl/*.py 合并 sha256 = `{code_digest.hexdigest()}`（无 git 仓库）",
        f"- 目录：`{out.relative_to(ROOT)}`",
        "",
        "## 1. 配置（config.json）",
        "",
        "| 字段 | 值 |",
        "|---|---|",
    ]
    for key in ("experiment", "model", "data", "manifest", "val", "val_manifest", "out", "resume",
                "rounds", "seed", "lr", "save_every", "eval_every", "scene_counts", "group_size",
                "update_epochs", "temperature", "kl_beta", "clip_epsilon", "semantic_weight",
                "time_weight", "sft_alpha", "weight_decay", "warmup_ratio", "max_grad_norm",
                "max_length", "attn_impl", "world", "accumulation", "zero_stage"):
        if key in config:
            lines.append(f"| {key} | `{config[key]}` |")
    lines += [
        "",
        "## 2. 训练动态（metrics.jsonl，100 轮）",
        "",
        f"- 轮数：{len(metric_rows)}；最终 optimizer updates：{metric_rows[-1].get('updates')}；每轮 GRPO 组数：{total_groups}（scene_counts={config['scene_counts']}）",
        "",
        "| 指标 | 前 10 轮均值 | 后 10 轮均值 | 全轮均值 | 最后一轮 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ("policy", "kl", "ce", "total_loss", "valid_groups"):
        vals = col(key)
        if vals:
            lines.append(f"| {key} | {st.mean(vals[:10]):.4f} | {st.mean(vals[-10:]):.4f} | {st.mean(vals):.4f} | {vals[-1]:.4f} |")
    for scene in ("C", "I", "BC", "BI"):
        vals = col(f"{scene}/reward")
        if vals:
            lines.append(f"| {scene}/reward（{scene_names[scene]}） | {st.mean(vals[:10]):.4f} | {st.mean(vals[-10:]):.4f} | {st.mean(vals):.4f} | {vals[-1]:.4f} |")
    lines += [
        "",
        "| 场景 | Active Group 平均占比 | 后 10 轮 Active 占比 |",
        "|---|---:|---:|",
    ]
    for scene in ("C", "I", "BC", "BI"):
        vals = col(f"{scene}/active")
        if vals:
            denom = {"C": config["scene_counts"][0], "I": config["scene_counts"][1],
                     "BC": config["scene_counts"][2], "BI": config["scene_counts"][3]}[scene]
            lines.append(f"| {scene_names[scene]} | {st.mean(vals) / denom:.3f} | {st.mean(vals[-10:]) / denom:.3f} |")
    lines += [
        "",
        "说明：metrics.jsonl 当前只记录各场景 reward 均值、active 组数与 active 计数；"
        "reward 方差、advantage 均值/方差、五态熵/概率、分源 CE loss 与梯度范数尚未记录（需新增诊断代码）。",
        "",
        "## 3. 验证集结果（贪心闭环，val.jsonl 3,063 事件）",
        "",
    ]
    for dev_file in dev_files:
        metrics = grouped(dev_file)
        lines += [f"### {dev_file.name}", ""] + dev_table(metrics) + [""]

    # 筛选判定与基线差异
    b0_metrics = json.load(open(ROOT / "outputs_rl/B0/metrics.json"))
    b0_bi = b0_metrics["BI/block_proxy"]["success"]
    cur_bi = latest_metrics["BI/block_proxy"]["success"]
    b0_early = b0_metrics["C/block_proxy/short"]["counts"]["early"] / b0_metrics["C/block_proxy/short"]["n"]
    cur_early = latest_metrics["C/block_proxy/short"]["counts"]["early"] / latest_metrics["C/block_proxy/short"]["n"]
    b0_timely = b0_metrics["C/block_proxy"]["counts"].get("timely", 0)
    cur_timely = latest_metrics["C/block_proxy"]["counts"].get("timely", 0)
    lines += [
        "## 4. 与 B0 对比及 §6.5 筛选判定（以最新 dev 为准）",
        "",
        "| 筛选项 | B0 | 本实验 | 判定 |",
        "|---|---:|---:|---|",
        f"| barge-in success 不得下降 | 96.77% | {100 * cur_bi:.2f}% | {'通过' if cur_bi >= b0_bi else '不通过'} |",
        f"| complete/short early 升幅 ≤1pp | {100 * b0_early:.2f}% | {100 * cur_early:.2f}% | {'通过' if cur_early <= b0_early + 0.01 else '不通过'} |",
        f"| complete/normal timely 降幅 ≤1pp（n=5，仅参考） | {b0_timely}/5 | {cur_timely}/5 | {'通过' if (b0_timely - cur_timely) / 5 <= 0.01 else '不通过（n=5 不可靠）'} |",
        "| barge-in P90 增幅 ≤40ms | — | 不可算（hits_with_time=0，block_proxy 无毫秒） | 不可判定 |",
        "",
        "结论：**" + ("通过 §6.5 筛选" if (cur_bi >= b0_bi and cur_early <= b0_early + 0.01) else "不通过 §6.5 筛选（barge-in 等关键项未达标，不得设为新基线）") + "**",
        "",
        "## 5. 逐事件配对分析（最新 dev）",
        "",
    ]
    b0_dev = ROOT / "outputs_rl/B0/baseline.jsonl"
    c1_dev = ROOT / "outputs_rl/C1/dev-100.jsonl"
    lines += paired_section("vs B0", paired_rows(b0_dev, latest_dev))
    if c1_dev.exists():
        lines += paired_section("vs C1 dev-100", paired_rows(c1_dev, latest_dev))
    lines += [
        "逐事件结果保存在本目录 `dev-*.jsonl`（每行含 kind/id/event/actions/outcome/reward 等字段）。",
        "",
        "## 6. 产物",
        "",
        f"- `{out.name}/metrics.json`：本报告根据最新 dev 生成的汇总（与 B0/metrics.json 同结构）。",
        f"- `{out.name}/metrics.jsonl`：逐轮训练指标；`{out.name}/dev-*.jsonl`：验证逐事件结果。",
        f"- 模型：`{out.name}/final/`，检查点：{', '.join(f'`{p.name}/`' for p in sorted(out.glob('state-*')) ) or '无'}。",
        "",
    ]
    (out / "experiment_report.md").write_text("\n".join(lines))
    print(f"wrote {out / 'metrics.json'} and {out / 'experiment_report.md'}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        report_dir(arg)
