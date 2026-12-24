#!/usr/bin/env python3
"""Plot RL training metrics from outputs_rl/*/metrics.jsonl.

Usage:
  python plots/plot_metrics.py
Outputs PNGs next to this script under plots/figs/.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1] / "outputs_rl"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)

KINDS = ["C", "I", "BC", "BI"]
NAMES = {"C": "complete", "I": "incomplete", "BC": "backchannel", "BI": "barge-in"}
EXPS = ["J0", "J1", "J3", "C1"]
SCENES = [("S_complete", "C"), ("S_incomplete", "I"), ("S_backchannel", "BC"), ("S_barge_in", "BI")]


def load(exp):
    p = BASE / exp / "metrics.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in open(p) if l.strip()]


def rollout_mean(x, w=5):
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = np.mean(x[lo:i + 1])
    return out


def plot_rewards():
    fig, axes = plt.subplots(1, len(EXPS), figsize=(6 * len(EXPS), 5), sharey=True)
    for ax, exp in zip(axes, EXPS):
        rows = load(exp)
        if not rows:
            ax.set_title(f"{exp} (missing)")
            continue
        x = [r["round"] for r in rows]
        for k in KINDS:
            y = [r.get(k + "/reward", np.nan) for r in rows]
            ax.plot(x, y, color=f"C{KINDS.index(k)}", alpha=0.2, lw=0.8)
            ax.plot(x, rollout_mean(y, 5), color=f"C{KINDS.index(k)}", lw=1.8, label=NAMES[k])
        ax.set_title(f"{exp}: training reward per event kind")
        ax.set_xlabel("round")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("mean reward per event group")
    fig.tight_layout()
    fig.savefig(OUT / "reward_curves_J0_J1_J3.png", dpi=130)
    plt.close(fig)


def plot_losses():
    cols = ["total_loss", "policy", "kl", "ce"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, cols):
        for exp in EXPS:
            rows = load(exp)
            if not rows:
                continue
            x = [r["round"] for r in rows]
            y = [r.get(col, 0.0) for r in rows]
            ax.plot(x, y, lw=1.2, label=exp)
        ax.set_title(col)
        ax.set_xlabel("round")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Loss terms vs round (raw per-round values)")
    fig.tight_layout()
    fig.savefig(OUT / "loss_curves_J0_J1_J3.png", dpi=130)
    plt.close(fig)


def plot_active():
    fig, axes = plt.subplots(1, len(EXPS), figsize=(6 * len(EXPS), 5), sharey=True)
    for ax, exp in zip(axes, EXPS):
        rows = load(exp)
        if not rows:
            continue
        x = [r["round"] for r in rows]
        for k in KINDS:
            g = [r.get(k + "/groups", 0) or 0 for r in rows]
            a = [r.get(k + "/active", 0) or 0 for r in rows]
            frac = [aa / gg if gg else np.nan for aa, gg in zip(a, g)]
            ax.plot(x, frac, color=f"C{KINDS.index(k)}", alpha=0.2, lw=0.8)
            ax.plot(x, rollout_mean(frac, 5), color=f"C{KINDS.index(k)}", lw=1.8, label=NAMES[k])
        ax.set_title(f"{exp}: active (non-zero-variance) groups fraction")
        ax.set_xlabel("round")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("active groups / sampled groups")
    fig.tight_layout()
    fig.savefig(OUT / "active_groups_J0_J1_J3.png", dpi=130)
    plt.close(fig)


def dev_summary(exp):
    """Final dev summary for J0/J1/J3 (last metrics row) or B0 metrics.json."""
    if exp == "B0":
        return json.loads((BASE / "B0" / "metrics.json").read_text())
    rows = load(exp)
    if not rows:
        return None
    return rows[-1].get("dev")


def dev_values(summary):
    if not summary:
        return None
    bi = summary.get("BI/block_proxy", {})
    inc = summary.get("I/block_proxy", {})
    bc = summary.get("BC/block_proxy", {})
    cs = summary.get("C/block_proxy/short", {})
    counts = cs.get("counts", {})
    n = cs.get("n", 0) or 0
    early = counts.get("early", 0) / n if n else None
    return {
        "barge-in success": bi.get("success"),
        "incomplete interrupt": inc.get("interrupt"),
        "backchannel interrupt": bc.get("interrupt"),
        "backchannel recognition": bc.get("recognition"),
        "complete/short early": early,
    }


def plot_dev():
    names = EXPS
    labels = ["barge-in success", "incomplete interrupt", "backchannel interrupt",
              "backchannel recognition", "complete/short early"]
    vals = {e: dev_values(dev_summary(e)) for e in ["B0"] + names}
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, lab in zip(axes, labels):
        xs = ["B0"] + names
        ys = [vals[e][lab] for e in xs if vals[e]]
        ax.bar(range(len(xs)), ys, color=["gray"] + [f"C{i}" for i in range(len(names))])
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(xs, rotation=0)
        ax.set_title(lab, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Final dev metrics: B0 vs J0/J1/J3 (val 3063 events, greedy closed-loop)")
    fig.tight_layout()
    fig.savefig(OUT / "dev_comparison_B0_J0_J1_J3.png", dpi=130)
    plt.close(fig)


def plot_dev_curve():
    """dev-50 vs dev-100 for J0/J1/J3 -> whether metrics still drift (not converged)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    keys = [("BI/block_proxy", "success", "barge-in success"),
            ("I/block_proxy", "interrupt", "incomplete interrupt"),
            ("BC/block_proxy", "interrupt", "backchannel interrupt")]
    for ax, (group, field, title) in zip(axes, keys):
        for exp in EXPS:
            rows = load(exp) or []
            pts = [(r["round"], r.get("dev", {}).get(group, {}).get(field))
                   for r in rows if r.get("dev")]
            pts = [(x, y) for x, y in pts if y is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=exp)
        ax.set_title(title)
        ax.set_xlabel("round")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("dev metric at round 50 vs 100 (still drifting -> not converged)")
    fig.tight_layout()
    fig.savefig(OUT / "dev50_vs_dev100.png", dpi=130)
    plt.close(fig)


def plot_single_scene():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (exp, k) in zip(axes.flat, SCENES):
        rows = load(exp)
        if not rows:
            ax.set_title(f"{exp} (missing)")
            continue
        x = [r["round"] for r in rows]
        y = [r.get(k + "/reward", np.nan) for r in rows]
        a = [r.get(k + "/active", 0) or 0 for r in rows]
        g = [r.get(k + "/groups", 0) or 0 for r in rows]
        frac = [aa / gg if gg else np.nan for aa, gg in zip(a, g)]
        ax.plot(x, y, color="C0", alpha=0.3, lw=0.8)
        ax.plot(x, rollout_mean(y, 3), color="C0", lw=1.8, label=f"{NAMES[k]} reward")
        ax2 = ax.twinx()
        ax2.plot(x, rollout_mean(frac, 3), color="C3", lw=1.2, alpha=0.7, label="active fraction")
        ax.set_title(f"{exp}: own-kind reward & active fraction")
        ax.set_xlabel("round")
        ax.grid(alpha=0.3)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "single_scene_curves.png", dpi=130)
    plt.close(fig)


def plot_c1():
    rows = load("C1")
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    x = [r["round"] for r in rows]

    ax = axes[0, 0]
    for k in KINDS:
        y = [r.get(k + "/reward", np.nan) for r in rows]
        ax.plot(x, y, color=f"C{KINDS.index(k)}", alpha=0.2, lw=0.8)
        ax.plot(x, rollout_mean(y, 5), color=f"C{KINDS.index(k)}", lw=1.8, label=NAMES[k])
    ax.set_title("C1: reward per event kind")
    ax.set_xlabel("round")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(x, [r.get("kl", 0) for r in rows], color="C3")
    ax.set_title("C1: KL (raw; beta=0.02)")
    ax.set_xlabel("round")
    ax.grid(alpha=0.3)

    ax = axes[0, 2]
    ax.plot(x, [r.get("policy", 0) for r in rows], color="C0")
    ax.set_title("C1: policy loss")
    ax.set_xlabel("round")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(x, [r.get("total_loss", 0) for r in rows], color="C2")
    ax.set_title("C1: total_loss")
    ax.set_xlabel("round")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    for k in KINDS:
        g = [r.get(k + "/groups", 0) or 0 for r in rows]
        a = [r.get(k + "/active", 0) or 0 for r in rows]
        frac = [aa / gg if gg else np.nan for aa, gg in zip(a, g)]
        ax.plot(x, frac, color=f"C{KINDS.index(k)}", alpha=0.2, lw=0.8)
        ax.plot(x, rollout_mean(frac, 5), color=f"C{KINDS.index(k)}", lw=1.8, label=NAMES[k])
    ax.set_title("C1: active group fraction")
    ax.set_xlabel("round")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    v0 = dev_values(dev_summary("B0"))
    v1 = dev_values(dev_summary("C1"))
    keys = ["barge-in success", "incomplete interrupt", "backchannel interrupt", "backchannel recognition"]
    xs = np.arange(len(keys))
    w = 0.36
    ax.bar(xs - w / 2, [v0[k] for k in keys], width=w, label="B0", color="gray")
    ax.bar(xs + w / 2, [v1[k] for k in keys], width=w, label="C1", color="C3")
    ax.set_xticks(xs)
    ax.set_xticklabels(["barge-in succ", "incomplete int", "backchannel int", "backchannel recog"],
                       fontsize=8, rotation=15)
    ax.set_title("C1 vs B0 dev (round 100)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)

    fig.suptitle("C1 (SCENE_COUNTS=3,3,3,3) convergence diagnostics")
    fig.tight_layout()
    fig.savefig(OUT / "C1_convergence.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    plot_rewards()
    plot_losses()
    plot_active()
    plot_dev()
    plot_dev_curve()
    plot_single_scene()
    plot_c1()
    print("wrote:", sorted(p.name for p in OUT.glob("*.png")))
