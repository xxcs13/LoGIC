"""Calibration of the decode evidence margin (0-GPU, stashed deployment logits).

For every row where the agreement arm has an override candidate (cand != base),
bin the normalized evidence margin m = (e_cand - e_base)/sigma and measure, per
bin: candidate correctness, base correctness, and the net effect of overriding.
If net gain rises monotonically with m, the margin is a calibrated evidence
signal and the 1-sigma gate sits on a justified operating curve.
Also: the disagreement arm binned by the runner-up evidence e[t2]/sigma.
"""
import json, math

DUMPS = {
    'vmme_q25': '/share/mosaic/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json',
    'mlvu_q25': '/share/mosaic/eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json',
    'vmme_q2vl': '/share/mosaic/eval/exp/videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme/output.json',
}
BINS = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 99.0)]

def softmax(z):
    mx = max(z); e = [math.exp(x - mx) for x in z]; s = sum(e)
    return [x / s for x in e]

agree_rows, dis_rows = [], []
for name, path in DUMPS.items():
    for r in json.load(open(path)):
        zf, zp = r.get('z_full'), r.get('z_prior')
        if not zf or not zp: continue
        C = len(zf)
        base = max(range(C), key=lambda i: zf[i])
        mu = sum(zf) / C
        sigma = max(math.sqrt(sum((x - mu) ** 2 for x in zf) / C), 1e-9)
        e = [f - p for f, p in zip(zf, zp)]
        ans = r['answer'].strip()
        letters = r['letters']
        if base == max(range(C), key=lambda i: zp[i]):
            f = softmax(zf); fbar = sum(f) / C
            plaus = [i for i in range(C) if f[i] >= fbar]
            cand = max(plaus, key=lambda i: e[i])
            if cand != base:
                m = (e[cand] - e[base]) / sigma
                agree_rows.append((m, letters[cand] == ans, letters[base] == ans))
        else:
            order = sorted(range(C), key=lambda i: -zf[i])
            t1, t2 = order[0], order[1]
            if e[t2] > e[t1] and e[t2] > 0:
                zgap = (zf[t1] - zf[t2]) / sigma
                dis_rows.append((zgap, letters[t2] == ans, letters[t1] == ans))

print(f'AGREEMENT ARM: {len(agree_rows)} rows with an override candidate')
print(f'{"margin bin":>12s} {"n":>5s} {"cand-correct":>12s} {"base-correct":>12s} {"net if overridden":>18s}')
for lo, hi in BINS:
    b = [x for x in agree_rows if lo <= x[0] < hi]
    if not b: continue
    c = sum(1 for x in b if x[1]) / len(b)
    bs = sum(1 for x in b if x[2]) / len(b)
    print(f'{f"[{lo},{hi})":>12s} {len(b):5d} {c*100:11.1f}% {bs*100:11.1f}% {(c-bs)*100:+17.1f}pp')

print(f'\nDISAGREEMENT ARM: {len(dis_rows)} rows with positive preferential runner-up evidence')
print(f'{"zf-gap bin":>12s} {"n":>5s} {"t2-correct":>12s} {"t1-correct":>12s} {"net if flipped":>16s}')
for lo, hi in [(0.0,0.5),(0.5,1.0),(1.0,1.5),(1.5,2.0),(2.0,99.0)]:
    b = [x for x in dis_rows if lo <= x[0] < hi]
    if not b: continue
    c = sum(1 for x in b if x[1]) / len(b)
    t1c = sum(1 for x in b if x[2]) / len(b)
    print(f'{f"[{lo},{hi})":>12s} {len(b):5d} {c*100:11.1f}% {t1c*100:11.1f}% {(c-t1c)*100:+15.1f}pp')
