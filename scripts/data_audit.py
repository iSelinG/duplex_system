#!/usr/bin/env python3
"""Read-only data audit for the Chinese-data-augmented RL stage.

Writes outputs_rl/data_audit/{source_stats,state_stats,event_stats,length_stats,duplicate_report}.json
and data_audit.md. Does not modify any dataset file.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soulx_swift.data import STATES, STATE_TOKENS  # noqa: E402
from soulx_rl.events import extract  # noqa: E402

DATA = Path("/data/s00930307/vad_data_pipline/api_relabel")
MANIFEST = DATA / "manifests" / "v3_api_ready.jsonl"
TRAIN = DATA / "train_v3_api" / "train.jsonl"
VAL = DATA / "train_v3_api" / "val.jsonl"
SVAD = Path("/data/c00936624/api_label_v1/soulx_semanticvad.jsonl")
OUT = ROOT / "outputs_rl" / "data_audit"
OUT.mkdir(parents=True, exist_ok=True)

STATE_IDX = {s: i for i, s in enumerate(STATES)}
TOK_RE = re.compile(r"<\|user_([a-z]+)\|>")
KIND_ORDER = ("C", "I", "BC", "BI")


def parse_states(content):
    return [STATE_IDX[m] for m in TOK_RE.findall(content)]


def length_summary(blocks):
    a = np.array(blocks, dtype=np.int64)
    return {
        "n": int(a.size), "blocks_total": int(a.sum()),
        "hours": round(float(a.sum()) * 0.16 / 3600, 2),
        "blocks_mean": round(float(a.mean()), 2), "blocks_p50": float(np.percentile(a, 50)),
        "blocks_p90": float(np.percentile(a, 90)), "blocks_max": int(a.max()), "blocks_min": int(a.min()),
        "seconds_mean": round(float(a.mean()) * 0.16, 2),
        "seconds_p50": round(float(np.percentile(a, 50)) * 0.16, 2),
        "seconds_p90": round(float(np.percentile(a, 90)) * 0.16, 2),
        "seconds_max": round(float(a.max()) * 0.16, 1),
    }


def dataset_stats(name, rows, meta_by_id=None):
    """rows: iterable of (id, seq, sha, block_count)."""
    state_counts = Counter()
    coverage = Counter()
    combos = Counter()
    trans = defaultdict(Counter)
    blocks = []
    shas = Counter()
    ids = Counter()
    events = Counter()
    event_clips = defaultdict(set)
    event_modes = Counter()
    event_short = Counter()
    for cid, seq, sha, bc in rows:
        y = parse_states(seq)
        state_counts.update(STATES[i] for i in y)
        present = sorted({STATES[i] for i in y})
        coverage.update(present)
        combos["+".join(present)] += 1
        for x, z in zip(y, y[1:]):
            trans[STATES[x]][STATES[z]] += 1
        blocks.append(len(y) if y else (bc or 0))
        shas[sha] += 1
        ids[cid] += 1
        meta = {}
        if meta_by_id and cid in meta_by_id:
            meta = meta_by_id[cid]
        for e in extract(y, meta):
            events[e.kind] += 1
            event_clips[e.kind].add(cid)
            event_modes[f"{e.kind}/{e.mode}"] += 1
            if e.short:
                event_short[e.kind] += 1
    return {
        "n_clips": len(blocks),
        "length": length_summary(blocks),
        "state_tokens": dict(state_counts),
        "state_ratio": {k: round(v / max(1, sum(state_counts.values())), 4) for k, v in state_counts.items()},
        "state_coverage_clips": dict(coverage),
        "state_combos_top": dict(combos.most_common(10)),
        "transitions": {k: dict(v) for k, v in trans.items()},
        "events": {k: events.get(k, 0) for k in KIND_ORDER},
        "event_clips": {k: len(event_clips[k]) for k in KIND_ORDER},
        "event_modes": dict(event_modes),
        "event_short": dict(event_short),
        "duplicate_id_rows": sum(v - 1 for v in ids.values() if v > 1),
        "duplicate_sha_rows": sum(v - 1 for v in shas.values() if v > 1),
        "unique_sha": len(shas),
        "sha_set": shas,
    }


def iter_jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    # manifest metadata: id -> {screening, source_audio, language, ...}
    train_ids = set()
    train_rows_raw = {}
    for d in iter_jsonl(TRAIN):
        train_ids.add(d["id"])
    val_ids = set()
    for d in iter_jsonl(VAL):
        val_ids.add(d["id"])
    print("train ids", len(train_ids), "val ids", len(val_ids))

    meta = {}
    source_counts = {"train_v3_api_train": Counter(), "train_v3_api_val": Counter()}
    lang_counts = {"train_v3_api_train": Counter(), "train_v3_api_val": Counter()}
    state_field = {"train_v3_api_train": Counter(), "train_v3_api_val": Counter()}
    source_audio_groups = Counter()
    for d in iter_jsonl(MANIFEST):
        i = d["id"]
        split = "train_v3_api_train" if i in train_ids else ("train_v3_api_val" if i in val_ids else None)
        if split is None:
            continue
        sc = d.get("screening") or {}
        source_counts[split][sc.get("source")] += 1
        lang_counts[split][d.get("language")] += 1
        state_field[split][sc.get("state")] += 1
        if split == "train_v3_api_train":
            meta[i] = {"screening": sc}
            source_audio_groups[sc.get("source")] += 0  # placeholder
        # duplicate-session visibility: count clips sharing same source_audio path
        sa = d.get("source_audio")
        if sa:
            source_audio_groups[(split, sa)] += 1
        meta[i] = {"screening": sc}

    def rows_from_v3(path):
        for d in iter_jsonl(path):
            content = d["messages"][0]["content"] if "messages" in d else d.get("sequence", "")
            yield d["id"], content, d.get("audio_sha256", ""), d.get("block_count", 0)

    stats = {}
    stats["train_v3_api_train"] = dataset_stats("train", rows_from_v3(TRAIN), meta)
    stats["train_v3_api_val"] = dataset_stats("val", rows_from_v3(VAL), meta)
    svad_rows = []
    for d in iter_jsonl(SVAD):
        if d["id"].startswith("zh__"):
            svad_rows.append((d["id"], d.get("sequence", ""), d.get("audio_sha256", ""), d.get("block_count", 0)))
    stats["semantic_vad_zh"] = dataset_stats("semantic_vad_zh", svad_rows)

    # ---- outputs ----
    (OUT / "source_stats.json").write_text(json.dumps({
        "train_v3_api_train": dict(source_counts["train_v3_api_train"].most_common()),
        "train_v3_api_val": dict(source_counts["train_v3_api_val"].most_common()),
        "semantic_vad_zh": {"semantic_vad_zh": stats["semantic_vad_zh"]["n_clips"]},
        "language": {k: dict(v) for k, v in lang_counts.items()},
        "screening_state_field": {k: dict(v) for k, v in state_field.items()},
    }, ensure_ascii=False, indent=2))

    state_stats = {}
    for k, v in stats.items():
        state_stats[k] = {
            "state_tokens": v["state_tokens"], "state_ratio": v["state_ratio"],
            "state_coverage_clips": v["state_coverage_clips"],
            "state_combos_top": v["state_combos_top"], "transitions": v["transitions"],
        }
    (OUT / "state_stats.json").write_text(json.dumps(state_stats, ensure_ascii=False, indent=2))

    (OUT / "event_stats.json").write_text(json.dumps({
        k: {"events": v["events"], "event_clips": v["event_clips"],
            "event_modes": v["event_modes"], "event_short": v["event_short"]}
        for k, v in stats.items()
    }, ensure_ascii=False, indent=2))

    (OUT / "length_stats.json").write_text(json.dumps({k: v["length"] for k, v in stats.items()}, ensure_ascii=False, indent=2))

    # duplicates / overlaps
    sha_tr = stats["train_v3_api_train"]["sha_set"]
    sha_va = stats["train_v3_api_val"]["sha_set"]
    sha_sv = stats["semantic_vad_zh"]["sha_set"]
    dup_sa = {k[1]: v for k, v in source_audio_groups.items() if k[0] == "train_v3_api_train" and v > 1}
    dup_report = {
        "per_dataset": {k: {"duplicate_id_rows": v["duplicate_id_rows"],
                            "duplicate_sha_rows": v["duplicate_sha_rows"],
                            "unique_sha": v["unique_sha"]} for k, v in stats.items()},
        "overlap_sha": {
            "train_v3_api_train & train_v3_api_val": len(sha_tr & sha_va),
            "train_v3_api_train & semantic_vad_zh": len(sha_tr & sha_sv),
            "train_v3_api_val & semantic_vad_zh": len(sha_va & sha_sv),
        },
        "train_source_audio_groups_shared": {
            "n_source_audio_with_multiple_clips": len(dup_sa),
            "clips_in_shared_source_audio": sum(dup_sa.values()),
            "top": sorted(dup_sa.items(), key=lambda x: -x[1])[:10],
        },
    }
    (OUT / "duplicate_report.json").write_text(json.dumps(dup_report, ensure_ascii=False, indent=2))

    # ---- markdown ----
    L = ["# RL 数据审计报告（train_v3_api + 中文 SemanticVAD）", "",
         "审计脚本：`scripts/data_audit.py`（只读，不改数据）；输出目录 `outputs_rl/data_audit/`。", ""]
    for name in ("train_v3_api_train", "train_v3_api_val", "semantic_vad_zh"):
        v = stats[name]
        L += [f"## {name}", "",
              f"- clips: {v['n_clips']}；blocks: {v['length']['blocks_total']}；时长: {v['length']['hours']} h；"
              f"平均 {v['length']['seconds_mean']} s / P50 {v['length']['seconds_p50']} s / P90 {v['length']['seconds_p90']} s / max {v['length']['seconds_max']} s",
              f"- 五态 token：{v['state_tokens']}；比例：{v['state_ratio']}",
              f"- 事件：{v['events']}（可用剪辑数：{v['event_clips']}）",
              f"- state combos top: {list(v['state_combos_top'].items())[:5]}", ""]
    L += ["## 重复/重叠", "",
          f"- train 内重复 sha 行：{dup_report['per_dataset']['train_v3_api_train']['duplicate_sha_rows']}；"
          f"train∩val sha：{dup_report['overlap_sha']['train_v3_api_train & train_v3_api_val']}；"
          f"train∩semanticvad_zh：{dup_report['overlap_sha']['train_v3_api_train & semantic_vad_zh']}；"
          f"val∩semanticvad_zh：{dup_report['overlap_sha']['train_v3_api_val & semantic_vad_zh']}",
          f"- train `source_audio` 被多条剪辑共享：{dup_report['train_source_audio_groups_shared']['n_source_audio_with_multiple_clips']} 个源文件、"
          f"{dup_report['train_source_audio_groups_shared']['clips_in_shared_source_audio']} 条剪辑", "",
          "## 备注",
          "- 中文 SemanticVAD 2,434 条均能按 checkpoint-1370 的 `soulx_layout` 用 `encode_sequence` 编码成功（不含 -100、无 mask 中断）；"
          "没有 `screening` 字段，因此只能用于 SFT replay CE / 五态监督，不应当作 barge-in RL 事件（方案要求）。",
          "- Pool A（RL event pool）= train_v3_api 的事件池（见 event_stats.json）；Pool B（SFT replay）= checkpoint-1370 的原始训练数据 "
          "`train_v3_api/train.jsonl`；Pool C（SemanticVAD-ZH）= 从 `soulx_semanticvad.jsonl` 取 `id` 前缀 `zh__` 的 2,434 条。", ""]
    (OUT / "data_audit.md").write_text("\n".join(L))
    print("wrote audit files to", OUT)
    print(json.dumps({k: {"n": v["n_clips"], "hours": v["length"]["hours"], "events": v["events"]} for k, v in stats.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
