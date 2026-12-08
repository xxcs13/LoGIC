"""Offline agreement scoring between the regex parser and the VLM decomposition (CPU-only).

Two decompositions are interchangeable downstream only if they induce the same option choice for
whatever order the localization step ends up deriving. That is checked exhaustively rather than by
string equality: the VLM's event indices are first aligned to the parser's by event text, then
`match_candidate` is compared over EVERY permutation of the event set, so a row counted as equivalent
is one the operator provably answers identically no matter where the encoder localizes the events.

Usage:
    python compare.py --raw raw_qwenvl25_7b.json
"""
import argparse
import itertools
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from utils.event_order.aggregate import match_candidate

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def norm_tokens(text):
    return set(re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split())


def jaccard(a, b):
    ta, tb = norm_tokens(a), norm_tokens(b)
    return len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0


def resolve(text, events):
    """The 1-based id of the event `text` names, by normalised equality then by unique containment."""
    want = norm_tokens(text)
    exact = [i + 1 for i, e in enumerate(events) if norm_tokens(e) == want]
    if len(exact) == 1:
        return exact[0]
    contained = [i + 1 for i, e in enumerate(events)
                 if want and (want <= norm_tokens(e) or norm_tokens(e) <= want)]
    return contained[0] if len(contained) == 1 else None


def orderings_to_perms(events, orderings):
    """Option orderings written as event text -> permutations of event ids (the code-side bookkeeping).

    Returns (perms, None) only when every named event resolves and every option is a full permutation
    of the event set; otherwise (None, reason). The permutation requirement is what the downstream
    matcher consumes, so a decomposition failing it carries no usable ordering.
    """
    ids = set(range(1, len(events) + 1))
    perms = {}
    for letter, seq in orderings.items():
        if not isinstance(seq, list):
            return None, "orderings_not_lists"
        resolved = [resolve(s, events) for s in seq]
        if any(r is None for r in resolved):
            return None, "unresolved_text"
        if set(resolved) != ids or len(resolved) != len(events):
            return None, "not_permutation"
        perms[str(letter)] = tuple(resolved)
    return perms, None


def best_alignment(vlm_events, regex_events):
    """Bijection vlm index -> regex id maximizing total event-text Jaccard.

    Exhaustive for the small event counts these questions carry; falls back to a greedy assignment
    when the factorial would be large. Returns (mapping, min pairwise Jaccard).
    """
    r_ids = sorted(regex_events)
    n = len(r_ids)
    v_idx = list(range(1, n + 1))
    sims = {(v, r): jaccard(vlm_events[v - 1], regex_events[r]) for v in v_idx for r in r_ids}
    if n <= 7:
        best, best_score = None, -1.0
        for perm in itertools.permutations(r_ids):
            score = sum(sims[(v, r)] for v, r in zip(v_idx, perm))
            if score > best_score:
                best, best_score = perm, score
        mapping = dict(zip(v_idx, best))
    else:
        mapping, taken = {}, set()
        for v in v_idx:
            r = max((r for r in r_ids if r not in taken), key=lambda r: sims[(v, r)])
            mapping[v], _ = r, taken.add(r)
    return mapping, min(sims[(v, r)] for v, r in mapping.items())


def downstream_equivalent(regex_perms, vlm_perms):
    """Whether both ordering maps select the same option for every possible derived order."""
    ids = sorted({e for perm in regex_perms.values() for e in perm})
    if sorted({e for perm in vlm_perms.values() for e in perm}) != ids:
        return False
    if set(regex_perms) != set(vlm_perms):
        return False
    return all(match_candidate(regex_perms, order) == match_candidate(vlm_perms, order)
               for order in itertools.permutations(ids))


def score_row(r):
    """Per-row verdict comparing the VLM decomposition against the regex parse."""
    vlm = r.get("vlm")
    fired = bool(isinstance(vlm, dict) and vlm.get("is_ordering") and vlm.get("orderings"))
    out = {"benchmark": r["benchmark"], "regex_fired": r["regex_fired"], "vlm_fired": fired}
    if not r["regex_fired"]:
        if not fired:
            out["verdict"] = "both_abstain"
            return out
        perms, reason = orderings_to_perms(vlm.get("events") or [], vlm["orderings"])
        # A decomposition failing the permutation check yields nothing the matcher can use, so it
        # abstains downstream exactly as the parser does today.
        out["verdict"] = "new_fire" if perms else "new_fire_invalid"
        out["reason"] = reason
        out["vlm_events"] = vlm.get("events")
        out["question"] = r["question"]
        return out
    if not fired:
        out["verdict"] = "vlm_refused"          # operator would stop firing on a row it fires on today
        return out

    regex_events, regex_perms = r["regex_events"], {k: tuple(v) for k, v in r["regex_orderings"].items()}
    regex_events = {int(k): v for k, v in regex_events.items()}
    events = vlm.get("events") or []
    if len(events) != len(regex_events):
        out["verdict"] = "size_mismatch"
        out["n_vlm_events"], out["n_regex_events"] = len(events), len(regex_events)
        return out
    own_perms, reason = orderings_to_perms(events, vlm["orderings"])
    if own_perms is None:
        out["verdict"] = reason              # the decomposition does not survive its own validity check
        return out
    try:
        mapping, min_j = best_alignment(events, regex_events)
        vlm_perms = {k: tuple(mapping[i] for i in seq) for k, seq in own_perms.items()}
    except Exception as e:
        out["verdict"] = "malformed_orderings"
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    out["text_jaccard_min"] = round(min_j, 3)
    out["verdict"] = "equivalent" if downstream_equivalent(regex_perms, vlm_perms) else "order_differs"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    args = ap.parse_args()
    rows = json.load(open(os.path.join(OUT_DIR, args.raw)))
    scored = [score_row(r) for r in rows]

    lines = [f"# VLM decomposition vs regex parser — `{args.raw}`\n"]
    for bench in ("mlvu", "videomme"):
        rs = [s for s in scored if s["benchmark"] == bench]
        on = [s for s in rs if s["regex_fired"]]
        off = [s for s in rs if not s["regex_fired"]]
        lines.append(f"\n## {bench}\n")
        lines.append(f"**Rows the parser fires on today: {len(on)}**\n")
        lines.append("| verdict | rows | share |\n|---|---|---|")
        for v in ("equivalent", "order_differs", "size_mismatch", "vlm_refused",
                  "unresolved_text", "not_permutation", "orderings_not_lists", "malformed_orderings"):
            n = sum(1 for s in on if s["verdict"] == v)
            if n:
                lines.append(f"| {v} | {n} | {100*n/len(on):.1f}% |")
        js = [s["text_jaccard_min"] for s in on if "text_jaccard_min" in s]
        if js:
            js_sorted = sorted(js)
            lines.append(f"\nEvent-text alignment (min pairwise Jaccard): "
                         f"median {js_sorted[len(js)//2]:.2f}, "
                         f"p10 {js_sorted[max(0, len(js)//10)]:.2f}, "
                         f"zero-overlap rows {sum(1 for j in js if j == 0)}")
        if off:
            lines.append(f"\n**Rows the parser does not fire on: {len(off)}**\n")
            lines.append("| verdict | rows |\n|---|---|")
            for v in ("new_fire", "new_fire_invalid", "both_abstain"):
                n = sum(1 for s in off if s["verdict"] == v)
                lines.append(f"| {v} | {n} |")

    report = "\n".join(lines) + "\n"
    stem = os.path.splitext(args.raw)[0].replace("raw_", "")
    with open(os.path.join(OUT_DIR, f"agreement_{stem}.md"), "w") as f:
        f.write(report)
    with open(os.path.join(OUT_DIR, f"scored_{stem}.json"), "w") as f:
        json.dump(scored, f, ensure_ascii=False, indent=1)
    print(report)


if __name__ == "__main__":
    main()
