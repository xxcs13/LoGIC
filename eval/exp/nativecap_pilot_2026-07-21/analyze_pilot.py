"""R3 design-#2 pilot analysis (0-GPU): paired comparison of the pilot arm (--sub_null_filter) vs the
deployed control rows (full subtitles) on the same 300 sampled long rows.

Control = eval/exp/videomme_own_baseline_qwen25vl_2026-07-18 (the deployed own_baseline stack run this
pilot's command replicates, minus the two new flags). Pairing key = (video_name, question).

PRE-REGISTERED PILOT KILL (set before the run): net (fix - break) <= 0  ->  design #2 dead (form level;
R3 then has two dead forms -> shelve-with-writeup). net > 0 -> request the full 4-cell A/B.
Pilot is TRIAGE ONLY (Rule 15/16): adoption is decided solely by the full deployment A/B.
"""
import json, math, os, sys

EXP = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(EXP, "qwenvl25_7b/videomme/output.json")
CONTROL = "/share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json"


def load(path):
    rows = json.load(open(path))
    out = {}
    for r in rows:
        k = (r["video_name"], r["question"])
        if k not in out:
            out[k] = r
    return out


def mcnemar_p(b, c):
    """Exact binomial two-sided McNemar on the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    def logC(n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    lo = min(b, c)
    tail = sum(math.exp(logC(n, k) - n * math.log(2)) for k in range(0, lo + 1))
    return min(1.0, 2 * tail)


def main():
    pilot = load(PILOT)
    control = load(CONTROL)
    keys = sorted(pilot.keys())
    missing = [k for k in keys if k not in control]
    if missing:
        print(f"[warn] {len(missing)} pilot rows missing from control — excluded")
    keys = [k for k in keys if k in control]
    fix = brk = both_r = both_w = 0
    fixes, breaks = [], []
    for k in keys:
        pc = control[k]["pred"] == control[k]["answer"]
        pp = pilot[k]["pred"] == pilot[k]["answer"]
        if pp and not pc:
            fix += 1; fixes.append(k)
        elif pc and not pp:
            brk += 1; breaks.append(k)
        elif pp:
            both_r += 1
        else:
            both_w += 1
    n = len(keys)
    acc_c = (both_r + brk) / n
    acc_p = (both_r + fix) / n
    p = mcnemar_p(brk, fix)
    print(f"paired rows: {n}   control acc {acc_c:.4f}  pilot acc {acc_p:.4f}")
    print(f"fix (control wrong -> pilot right): {fix}")
    print(f"break (control right -> pilot wrong): {brk}")
    print(f"net: {fix - brk:+d} rows ({100*(fix-brk)/n:+.2f}pp on the sample)   McNemar p = {p:.4g}")
    print("fixes:", fixes[:10])
    print("breaks:", breaks[:10])
    verdict = "KILLED (net <= 0): design #2 dead at form level; R3 -> shelve-with-writeup" \
        if fix - brk <= 0 else "PASSES pilot triage: request the full 4-cell deployment A/B"
    print(f"PRE-REGISTERED PILOT VERDICT: {verdict}")


if __name__ == "__main__":
    main()
