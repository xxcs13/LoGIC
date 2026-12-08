"""Offline simulation of the split decomposition: events from the VLM, orderings resolved in code.

The VLM supplies only the event list, which it reproduces exactly. Each option is then turned into an
ordering by code, under one rule rather than a per-notation taxonomy: resolve the option's pieces
against the event list by name where the option spells the events out, and otherwise read the option's
ordinal references as positions into that list. Scored against the regex parser by the same exhaustive
downstream-equivalence test, so a row counted as equivalent is one the operator answers identically
however the encoder localises.

Usage:
    python hybrid.py --raw raw_qwenvl25_7b.json
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from compare import best_alignment, downstream_equivalent, norm_tokens
from utils.event_order.decompose import _events_in_stem

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CIRCLED = {chr(0x2460 + i): i + 1 for i in range(10)}


def strip_letter(cand):
    return re.sub(r"^[A-E][\.\)]\s*", "", cand.strip())


def by_name(option, events):
    """Order of the events named inside `option`, by where each one's text appears."""
    body = option.lower()
    at = {}
    for i, e in enumerate(events):
        norm = re.sub(r"[^a-z0-9 ]", " ", str(e).lower()).strip()
        pos = body.find(norm) if norm else -1
        if pos < 0:                                    # try the event's words in sequence
            words = [w for w in norm.split() if len(w) > 2]
            pos = body.find(" ".join(words)) if words else -1
        if pos < 0:
            return None
        at[i + 1] = pos
    if len(set(at.values())) != len(at):
        return None
    return tuple(sorted(at, key=lambda i: at[i]))


def by_ordinal(option, n):
    """Order given by the option's ordinal references, read as 1-based positions into the event list."""
    body = strip_letter(option)
    circ = [CIRCLED[c] for c in body if c in CIRCLED]
    if len(circ) == n:
        return tuple(circ)
    digits = [int(x) for x in re.findall(r"\d+", body)]
    if len(digits) == n:
        return tuple(digits)
    letters = [ord(c) - 96 for c in re.findall(r"(?<![a-z])([a-e])(?![a-z])", body.lower())]
    if len(letters) == n:
        return tuple(letters)
    return None


def hybrid_orderings(events, candidates, letters):
    """-> (perms, None) when every option resolves to a full permutation, else (None, reason)."""
    n = len(events)
    ids = set(range(1, n + 1))
    perms, how = {}, None
    for letter, cand in zip(letters, candidates):
        seq = by_name(strip_letter(cand), events)
        route = "name"
        if seq is None:
            seq = by_ordinal(cand, n)
            route = "ordinal"
        if seq is None:
            return None, "unresolved_option"
        if set(seq) != ids or len(seq) != n:
            return None, "not_permutation"
        perms[str(letter)] = seq
        how = route if how in (None, route) else "mixed"
    return perms, how


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    args = ap.parse_args()
    rows = json.load(open(os.path.join(OUT_DIR, args.raw)))

    tally, routes, scored = Counter(), Counter(), []
    for r in rows:
        if not r["regex_fired"]:
            continue
        _, mode, _ = _events_in_stem(r["question"])
        fam = "stem" if mode in ("num", "alpha", "circled") else "named"
        key = (r["benchmark"], fam)
        vlm = r.get("vlm")
        if not (isinstance(vlm, dict) and vlm.get("is_ordering") and vlm.get("events")):
            tally[key + ("vlm_refused",)] += 1
            continue
        events = vlm["events"]
        rx_events = {int(k): v for k, v in r["regex_events"].items()}
        if len(events) != len(rx_events):
            tally[key + ("size_mismatch",)] += 1
            continue
        perms, how = hybrid_orderings(events, r["candidates"], r["letters"])
        if perms is None:
            tally[key + (how,)] += 1
            continue
        routes[key + (how,)] += 1
        mapping, _ = best_alignment(events, rx_events)
        relabelled = {k: tuple(mapping[i] for i in seq) for k, seq in perms.items()}
        rx_perms = {k: tuple(v) for k, v in r["regex_orderings"].items()}
        ok = downstream_equivalent(rx_perms, relabelled)
        tally[key + ("equivalent" if ok else "order_differs",)] += 1
        scored.append({"benchmark": r["benchmark"], "family": fam, "route": how,
                       "equivalent": ok, "question": r["question"][:120]})

    stem = os.path.splitext(args.raw)[0].replace("raw_", "")
    lines = [f"# Split decomposition (VLM events + code orderings) — `{args.raw}`\n"]
    for bench in ("mlvu", "videomme"):
        for fam in ("stem", "named"):
            sub = {k[2]: v for k, v in tally.items() if k[0] == bench and k[1] == fam}
            if not sub:
                continue
            tot = sum(sub.values())
            eq = sub.get("equivalent", 0)
            lines.append(f"\n## {bench} · {fam} — {eq}/{tot} equivalent ({100*eq/tot:.1f}%)\n")
            lines.append("| verdict | rows |\n|---|---|")
            for v, n in sorted(sub.items(), key=lambda kv: -kv[1]):
                lines.append(f"| {v} | {n} |")
            rt = {k[2]: v for k, v in routes.items() if k[0] == bench and k[1] == fam}
            if rt:
                lines.append("\nresolved by: " + ", ".join(f"{k} {v}" for k, v in sorted(rt.items())))
    report = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, f"hybrid_{stem}.md"), "w") as f:
        f.write(report)
    with open(os.path.join(OUT_DIR, f"hybrid_scored_{stem}.json"), "w") as f:
        json.dump(scored, f, ensure_ascii=False, indent=1)
    print(report)


if __name__ == "__main__":
    main()
