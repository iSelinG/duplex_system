#!/usr/bin/env python3
"""Read-only extended audit of train/val data (new diagnostic script; no training changes)."""
import json, re, sys
from collections import Counter, defaultdict
from array import array
from pathlib import Path
import numpy as np

ROOT = Path('/data/s00930307/2012_training/rl-training-20261222')
sys.path.insert(0, str(ROOT))
from soulx_swift.data import STATES
from soulx_rl.events import extract, runs, ID, N, C, I, BC

DATA = Path('/data/s00930307/vad_data_pipline/api_relabel')
TRAIN = DATA / 'train_v3_api' / 'train.jsonl'
VAL = DATA / 'train_v3_api' / 'val.jsonl'
MANIFEST = DATA / 'manifests' / 'v3_api_ready.jsonl'
OUT = ROOT / 'outputs_rl' / 'system_audit_20261223'
STATE_IDX = {s: i for i, s in enumerate(STATES)}
TOK_RE = re.compile(r'<\|user_([a-z]+)\|>')
KINDS = ('C', 'I', 'BC', 'BI')

def parse_states(content):
    return [STATE_IDX[m] for m in TOK_RE.findall(content)]

def iter_jsonl(p):
    with open(p) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def pct(n, d):
    return round(100.0 * n / d, 2) if d else None

def qsummary(a):
    if not len(a):
        return {}
    x = np.asarray(a, dtype=np.float64)
    return dict(n=int(x.size), sum=float(x.sum()), mean=round(float(x.mean()), 3),
                p50=round(float(np.percentile(x, 50)), 3), p90=round(float(np.percentile(x, 90)), 3),
                min=int(x.min()), max=int(x.max()))

def main():
    train_ids = set(json.loads(l)['id'] for l in open(TRAIN))
    val_ids = set(json.loads(l)['id'] for l in open(VAL))
    print('ids', len(train_ids), len(val_ids))

    # manifest join; keep only needed fields
    meta = {}
    manifest_presence = Counter()
    source_groups = {'train': set(), 'val': set()}
    source_ids = {'train': set(), 'val': set()}
    source_shas = {'train': set(), 'val': set()}
    source_audios = {'train': set(), 'val': set()}
    for r in iter_jsonl(MANIFEST):
        i = r['id']
        sp = 'train' if i in train_ids else ('val' if i in val_ids else None)
        if sp is None:
            continue
        for k in ('label_sources', 'rl_events', 'decision_ms', 'duration_ms'):
            if k in r:
                manifest_presence[(sp, k)] += 1
        sc = r.get('screening') or {}
        meta[i] = dict(screening=sc, source=sc.get('source'), language=r.get('language'),
                       source_id=r.get('source_id'), source_group_id=r.get('source_group_id'),
                       source_audio=r.get('source_audio'), source_sha256=r.get('source_sha256'),
                       audio_sha256=r.get('audio_sha256'), duration_s=sc.get('duration_s'))
        source_groups[sp].add(r.get('source_group_id'))
        source_ids[sp].add(r.get('source_id'))
        source_shas[sp].add(r.get('source_sha256'))
        source_audios[sp].add(r.get('source_audio'))

    out = {}
    row_shas = {'train': Counter(), 'val': Counter()}
    for split, path in (('train', TRAIN), ('val', VAL)):
        st = dict(
            clips=0, blocks=0, states=Counter(), split_field=Counter(), label_completion=Counter(),
            training_schema=Counter(), timeline_version=Counter(), mask_all_ones=0, mask_has_zero=0,
            mask_length_mismatch=0, label_presence=Counter(), row_sha_mismatch_manifest=0,
            event_counts=Counter(), event_clips=defaultdict(set), event_modes=Counter(),
            event_times_nonempty=Counter(), event_sources=defaultdict(Counter),
            event_languages=defaultdict(Counter), event_short=Counter(),
            winlen=defaultdict(lambda: array('I')), semlen=defaultdict(lambda: array('I')),
            pauselen=defaultdict(lambda: array('I')), clips_events=array('I'),
            clips_by_kind=defaultdict(lambda: array('I')),
            clips_with_event=0, no_event_clips=0, no_event_combos=Counter(),
            no_event_screening=Counter(), raw_runs={'C': 0, 'I': 0, 'BC': 0, 'N': 0},
            c_skipped_no_prev_N=0, i_skipped_no_prev_N=0, i_skipped_follow_non_N=0,
            bi_screening_clips=0, bi_screening_no_N=0, bi_screening_with_event=0,
            bi_source=Counter(), bi_language=Counter(), bi_blocks=array('I'),
            bi_distinct_source_audio=set(), bi_distinct_source_group=set(),
            bi_event_sources=Counter(), bi_event_languages=Counter(),
            extract_errors=Counter(),
            short_tail_bins={True: Counter(), False: Counter()},
            short_stop_a_bins={True: Counter(), False: Counter()},
            tail_first_state={True: Counter(), False: Counter()},
            tail_last_state={True: Counter(), False: Counter()},
            tail_contains={True: Counter(), False: Counter()},
            endpoint_silence=Counter(),
            complete_total=0,
        )
        # manifest presence rows for split
        for k in ('label_sources', 'rl_events', 'decision_ms', 'duration_ms'):
            st['label_presence'][k] = manifest_presence.get((split, k), 0)
        for line in open(path):
            r = json.loads(line)
            cid = r['id']
            content = r['messages'][0]['content'] if 'messages' in r else r.get('sequence', '')
            y = parse_states(content)
            st['clips'] += 1; st['blocks'] += len(y); st['states'].update(STATES[i] for i in y)
            st['split_field'][r.get('split')] += 1
            st['label_completion'][r.get('label_completion')] += 1
            st['training_schema'][r.get('training_schema')] += 1
            st['timeline_version'][r.get('timeline_version')] += 1
            blm = r.get('block_loss_mask')
            if blm is not None:
                if len(blm) != len(y): st['mask_length_mismatch'] += 1
                if all(v == 1 for v in blm): st['mask_all_ones'] += 1
                else: st['mask_has_zero'] += 1
            for k in ('label_sources', 'rl_events', 'decision_ms', 'duration_ms'):
                if k in r: st['label_presence'][('row', k)] += 1
            sha = r.get('audio_sha256')
            row_shas[split][sha] += 1
            m = meta.get(cid, {})
            if m.get('audio_sha256') and sha and m['audio_sha256'] != sha:
                st['row_sha_mismatch_manifest'] += 1
            st['endpoint_silence'][r.get('endpoint_silence_blocks')] += 1
            # raw runs
            for kind, label in (('C', C), ('I', I), ('BC', BC), ('N', N)):
                st['raw_runs'][kind] += sum(1 for _ in runs(y, label))
            scr_state = (m.get('screening') or {}).get('state')
            if scr_state == 'barge-in':
                st['bi_screening_clips'] += 1
                st['bi_source'][m.get('source')] += 1
                st['bi_language'][m.get('language')] += 1
                st['bi_blocks'].append(len(y))
                if len(y) and any(v == N for v in y):
                    pass
                else:
                    st['bi_screening_no_N'] += 1
                if m.get('source_audio'): st['bi_distinct_source_audio'].add(m['source_audio'])
                if m.get('source_group_id'): st['bi_distinct_source_group'].add(m['source_group_id'])
            # extraction skip reasons replicated lightly
            if C in y:
                last = 0
                for a, j in runs(y, C):
                    start = next((b for b in range(last, a) if y[b] == N), None)
                    last = j
                    if start is None:
                        st['c_skipped_no_prev_N'] += 1
            if I in y:
                for a, j in runs(y, I):
                    if a == 0 or y[a-1] != N:
                        st['i_skipped_no_prev_N'] += 1
                        continue
                    jj = j
                    while jj < len(y) and y[jj] in (I, ID):
                        jj += 1
                    if jj < len(y) and y[jj] != N and not (scr_state == 'incomplete' and C not in y):
                        st['i_skipped_follow_non_N'] += 1
            try:
                events = list(extract(y, m))
            except Exception as exc:
                st['extract_errors'][type(exc).__name__ + ': ' + str(exc)[:80]] += 1
                events = []
            ev_kinds = Counter()
            if events:
                st['clips_with_event'] += 1
            else:
                st['no_event_clips'] += 1
                present = '+'.join(sorted({STATES[i] for i in y}))
                st['no_event_combos'][present] += 1
                st['no_event_screening'][scr_state] += 1
            st['clips_events'].append(len(events))
            for e in events:
                st['event_counts'][e.kind] += 1
                ev_kinds[e.kind] += 1
                st['event_clips'][e.kind].add(cid)
                st['event_modes'][f'{e.kind}/{e.mode}'] += 1
                if e.times: st['event_times_nonempty'][e.kind] += 1
                st['event_sources'][e.kind][m.get('source')] += 1
                st['event_languages'][e.kind][m.get('language')] += 1
                if e.short: st['event_short'][e.kind] += 1
                st['winlen'][e.kind].append(len(e.window))
                st['semlen'][e.kind].append(len(e.semantic))
                st['pauselen'][e.kind].append(len(e.pause))
                if e.kind == 'BI':
                    st['bi_screening_with_event'] += 1
                    st['bi_event_sources'][m.get('source')] += 1
                    st['bi_event_languages'][m.get('language')] += 1
                if e.kind == 'C':
                    st['complete_total'] += 1
                    a = e.anchor
                    tail_len = len(y) - (a + 1)
                    # bins of number of blocks after gold complete anchor
                    b = '0' if tail_len <= 0 else '1' if tail_len == 1 else '2' if tail_len == 2 else '3-4' if tail_len <= 4 else '>=5'
                    st['short_tail_bins'][bool(e.short)][b] += 1
                    # code's stop-a criterion
                    stop_a = e.stop - a
                    sb = '<=2' if stop_a <= 2 else '3' if stop_a == 3 else '4' if stop_a == 4 else '5' if stop_a == 5 else '>5'
                    st['short_stop_a_bins'][bool(e.short)][sb] += 1
                    tail = y[a+1:]
                    if tail:
                        st['tail_first_state'][bool(e.short)][STATES[tail[0]]] += 1
                        st['tail_last_state'][bool(e.short)][STATES[tail[-1]]] += 1
                        present_tail = sorted({STATES[i] for i in tail})
                        for name in present_tail:
                            st['tail_contains'][bool(e.short)][name] += 1
                    else:
                        st['tail_first_state'][bool(e.short)]['END'] += 1
                        st['tail_last_state'][bool(e.short)]['END'] += 1
            for kind in KINDS:
                if ev_kinds.get(kind):
                    st['clips_by_kind'][kind].append(ev_kinds[kind])
        # finalize
        res = dict(
            clips=st['clips'], blocks=st['blocks'],
            states=dict(st['states']),
            state_ratio={k: round(v / max(1, st['blocks']), 4) for k, v in st['states'].items()},
            split_field=dict(st['split_field']), label_completion=dict(st['label_completion']),
            training_schema=dict(st['training_schema']), timeline_version=dict(st['timeline_version']),
            mask_all_ones=st['mask_all_ones'], mask_has_zero=st['mask_has_zero'], mask_length_mismatch=st['mask_length_mismatch'],
            label_presence={str(k): v for k, v in st['label_presence'].items()},
            row_sha_mismatch_manifest=st['row_sha_mismatch_manifest'],
            event_counts=dict(st['event_counts']),
            event_clips={k: len(v) for k, v in st['event_clips'].items()},
            event_modes=dict(st['event_modes']),
            event_times_nonempty=dict(st['event_times_nonempty']),
            event_short=dict(st['event_short']),
            event_sources={k: dict(v) for k, v in st['event_sources'].items()},
            event_languages={k: dict(v) for k, v in st['event_languages'].items()},
            winlen={k: qsummary(st['winlen'][k]) for k in KINDS},
            semlen={k: qsummary(st['semlen'][k]) for k in KINDS},
            pauselen={k: qsummary(st['pauselen'][k]) for k in KINDS},
            clips_events=qsummary(st['clips_events']),
            clips_by_kind={k: qsummary(st['clips_by_kind'][k]) for k in KINDS if len(st['clips_by_kind'][k])},
            clips_with_event=st['clips_with_event'], no_event_clips=st['no_event_clips'],
            no_event_combos=dict(st['no_event_combos'].most_common(15)),
            no_event_screening=dict(st['no_event_screening']),
            raw_runs=dict(st['raw_runs']),
            c_skipped_no_prev_N=st['c_skipped_no_prev_N'],
            i_skipped_no_prev_N=st['i_skipped_no_prev_N'],
            i_skipped_follow_non_N=st['i_skipped_follow_non_N'],
            bi_screening_clips=st['bi_screening_clips'], bi_screening_no_N=st['bi_screening_no_N'],
            bi_screening_with_event=st['bi_screening_with_event'],
            bi_source=dict(st['bi_source']), bi_language=dict(st['bi_language']),
            bi_blocks=qsummary(st['bi_blocks']),
            bi_distinct_source_audio=len(st['bi_distinct_source_audio']),
            bi_distinct_source_group=len(st['bi_distinct_source_group']),
            bi_event_sources=dict(st['bi_event_sources']), bi_event_languages=dict(st['bi_event_languages']),
            extract_errors=dict(st['extract_errors']),
            short_tail_bins={str(k): dict(v) for k, v in st['short_tail_bins'].items()},
            short_stop_a_bins={str(k): dict(v) for k, v in st['short_stop_a_bins'].items()},
            tail_first_state={str(k): dict(v) for k, v in st['tail_first_state'].items()},
            tail_last_state={str(k): dict(v) for k, v in st['tail_last_state'].items()},
            tail_contains={str(k): dict(v) for k, v in st['tail_contains'].items()},
            endpoint_silence_top=dict(st['endpoint_silence'].most_common(10)),
            complete_total=st['complete_total'],
        )
        out[split] = res
        print('done', split, 'clips', st['clips'], 'events', dict(st['event_counts']))
        del st  # free arrays
    overlap = {
        'ids': len(train_ids & val_ids),
        'audio_sha256': len(set(row_shas['train']) & set(row_shas['val'])),
        'manifest_audio_sha256': len({m['audio_sha256'] for m in meta.values() if False}),
        'source_id': len(source_ids['train'] & source_ids['val']),
        'source_group_id': len(source_groups['train'] & source_groups['val']),
        'source_sha256': len(source_shas['train'] & source_shas['val']),
        'source_audio': len(source_audios['train'] & source_audios['val']),
        'train_dup_sha_rows': sum(v - 1 for v in row_shas['train'].values() if v > 1),
        'val_dup_sha_rows': sum(v - 1 for v in row_shas['val'].values() if v > 1),
        'train_unique_sha': len(row_shas['train']), 'val_unique_sha': len(row_shas['val']),
        'train_unique_source_group_id': len(source_groups['train']), 'val_unique_source_group_id': len(source_groups['val']),
    }
    out['overlap'] = overlap
    json.dump(out, open(OUT / 'extended_data_stats.json', 'w'), ensure_ascii=False, indent=2)
    print('wrote', OUT / 'extended_data_stats.json')
    print(json.dumps({'train_events': out['train']['event_counts'], 'val_events': out['val']['event_counts'],
                      'train_clips_events': out['train']['clips_events'], 'val_clips_events': out['val']['clips_events'],
                      'train_bi_screening': out['train']['bi_screening_clips'], 'val_bi_screening': out['val']['bi_screening_clips'],
                      'train_complete_total': out['train']['complete_total'], 'val_complete_total': out['val']['complete_total'],
                      'overlap': overlap}, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
