"""Offline candidate for the second score of one room target/action pair.

Keep the original full answer available for comparison. Neither the cache nor
the comparison is shared between requests. This module has no device client.
"""

import math
from statistics import median


def cut_for_probe(n):
    """Leave the measured 230-token differing tail and a two-token guard."""
    return ((n - 232) // 64) * 64 if 640 <= n <= 2048 else 0


def compare_cached_vote(answers, actions, power, full):
    """Accept only a decisive power change, otherwise charge a full rescore."""
    probabilities = answers["probabilities"]
    if (not actions or len(probabilities) != len(actions)
            or not all(math.isfinite(x) and 0 <= x <= 1 for x in probabilities)
            or abs(sum(probabilities) - 1) > 1e-4):
        raise ValueError("invalid candidate score")
    best = max(probabilities)
    chosen = actions[probabilities.index(best)]
    if best >= 0.95 and ((power is False and chosen == "turn_on")
                         or (power is True and chosen == "turn_off")):
        return answers, False
    rescored = full()
    return {**rescored, "latency_ms": answers["latency_ms"] + rescored["latency_ms"]}, True


def paired_summary(rows):
    """Compare complete receipts excluding timing. Never count two missing labels as a pass."""
    pairs = {}
    for row in rows:
        key = row["g"], row["f"], row["i"]
        pair = pairs.setdefault(key, {})
        mode = row["m"]
        if type(mode) is not int or mode not in (0, 1) or mode in pair:
            raise ValueError("duplicate or unknown arm")
        if (not row["digest"] or not math.isfinite(row["ms"]) or row["ms"] < 0
                or (row["ok"] is not None and type(row["ok"]) is not bool)):
            raise ValueError("invalid evidence")
        pair[mode] = row
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("incomplete comparison")
    report = {}
    for group in sorted({key[0] for key in pairs}):
        trials = [(p[0], p[1]) for key, p in pairs.items() if key[0] == group]
        if any((u["ok"] is None) != (v["ok"] is None) for u, v in trials):
            raise ValueError("inconsistent labels")
        scores = []
        for arm in zip(*trials, strict=True):
            times = sorted(r["ms"] for r in arm)
            scores.append({
                "median_ms": median(times),
                "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
                "matched": sum(r["ok"] is True for r in arm),
                "reuse": sum(bool(r.get("reuse")) for r in arm),
            })
        report[group] = {
            "cases": len(trials),
            "labelled": sum(u["ok"] is not None for u, _ in trials),
            "different": sum(u["digest"] != v["digest"] for u, v in trials),
            "losses": sum(u["ok"] is True and v["ok"] is False for u, v in trials),
            "reruns": sum(v.get("repeat") is True for _, v in trials),
            "saved_ms": median(u["ms"] - v["ms"] for u, v in trials),
            "baseline": scores[0],
            "probe": scores[1],
        }
    return report
