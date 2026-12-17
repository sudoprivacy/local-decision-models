"""Compare a frozen scene model and a trained candidate offline, without a device executor."""

from home_scene_nomination import review


def choices(raw, names):
    """Evaluate all registered spans including overlapping names; never assume the longest wins."""
    if not names or len(set(names)) != len(names) or not all(isinstance(n, str) and n.strip() for n in names):
        raise ValueError("Unique, non-empty registered names required")
    indexed = [(i, name) for i, name in enumerate(names) if raw.count(name) == 1]
    specs = [review(raw, name, reverse=reverse) for _, name in indexed for reverse in (False, True)]
    return [i for i, _ in indexed], specs


def resolve(indices, votes):
    """A disagreement is not a vote against an alternative. Only select on complete agreement."""
    if len(votes) != 2 * len(indices) or any(type(vote) is not bool for vote in votes):
        raise ValueError("Expected two binary decisions for every title")
    confirmed = []
    for j, index in enumerate(indices):
        first, second = votes[2 * j:2 * j + 2]
        if first != second:
            return "disagree", None
        if first:
            confirmed.append(index)
    if len(confirmed) > 1:
        return "conflict", None
    if confirmed:
        return "selected", confirmed[0]
    return ("negative" if indices else "no_span"), None
