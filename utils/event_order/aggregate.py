"""Deterministic aggregation: sort the localized events by time and select the matching option."""


def kendall_tau(perm, reference):
    """# of discordant pairs between `perm` and `reference` (both sequences over the same id set)."""
    rank = {x: i for i, x in enumerate(reference)}
    seq = [rank[x] for x in perm if x in rank]
    return sum(1 for i in range(len(seq)) for j in range(i + 1, len(seq)) if seq[i] > seq[j])


def derived_order(positions):
    return tuple(sorted(positions, key=lambda e: positions[e]))


def min_separation(positions):
    """Smallest gap (in frames/seconds) between adjacent localized events."""
    vals = sorted(positions.values())
    return min((vals[i + 1] - vals[i] for i in range(len(vals) - 1)), default=0)


def match_candidate(candidate_orderings, order):
    """Pick the option whose ordering is most concordant with `order` (min Kendall-tau).
    Returns None on a tie (ambiguous -> the gate will keep the holistic answer)."""
    scores = {letter: -kendall_tau(perm, order) for letter, perm in candidate_orderings.items()}
    best = max(scores.values())
    winners = [letter for letter, s in scores.items() if s == best]
    return winners[0] if len(winners) == 1 else None
