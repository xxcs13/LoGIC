"""Three-way reproducibility control on the 13 flip videos.

Compares, on the same (video_name, question) keys:
  ctrl_a (new code, fresh run)  vs  cell4 vmme_q25 (new code, first run)   -> same-code churn
  ctrl_b (old code, fresh run)  vs  the 2026-07-18 deployed dump (old code) -> same-code churn, old side
Reports per pair: rows, pred flips, pred_base flips, pe_diag diffs, max |z_full delta|.
"""
import json
import sys

VIDS = {v.strip() for v in open('eval/exp/cell4_2026-07-22/flip_videos.txt') if v.strip()}


def load(path):
    rows = json.load(open(path))
    return {(r['video_name'], r['question']): r for r in rows if r['video_name'] in VIDS}


def cmp(name, a, b):
    n = flips = base = pe = 0
    zmax = 0.0
    for k, r in a.items():
        o = b.get(k)
        if o is None:
            continue
        n += 1
        flips += r['pred'] != o['pred']
        base += r.get('pred_base') != o.get('pred_base')
        pe += r.get('pe_diag') != o.get('pe_diag')
        if r.get('z_full') and o.get('z_full'):
            zmax = max(zmax, max(abs(x - y) for x, y in zip(r['z_full'], o['z_full'])))
    print(f'{name}: rows={n} pred_flips={flips} pred_base_flips={base} pe_diag_diffs={pe} max_zdelta={zmax}')


if __name__ == '__main__':
    which = sys.argv[1]
    if which in ('a', 'both'):
        cmp('ctrl_a vs cell4(new-code run1)',
            load('eval/exp/cell4_2026-07-22/ctrl_a/qwenvl25_7b/videomme/output.json'),
            load('eval/exp/cell4_2026-07-22/vmme_q25/qwenvl25_7b/videomme/output.json'))
    if which in ('b', 'both'):
        cmp('ctrl_b vs 07-18 dump (old-code run1)',
            load('eval/exp/cell4_2026-07-22/ctrl_b/qwenvl25_7b/videomme/output.json'),
            load('eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json'))
