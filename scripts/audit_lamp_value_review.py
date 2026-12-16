"""Offline comparison of lamp proposal reviews. No dispatch."""

from home_lamp_effects import goal_specs, power_specs


def _compare(specs, option_votes, expected):
    # Keep the exact deployment kernel for batches of up to four. No decision is dispatched.
    elapsed = 0
    result = []
    for start in range(0, len(specs), 4):
        part = specs[start:start + 4]
        answers, cost = option_votes(part, "default")
        votes = list(answers)
        if len(votes) != len(part) or any(v not in spec[2] for v, spec in zip(votes, part)):
            raise ValueError("Incomplete coverage assessment")
        result.extend(votes)
        elapsed += cost
    return [x == y for x, y in zip(result, expected, strict=True)], elapsed


def measure(text, row, plan, option_votes):
    specs = goal_specs(text, row, plan)
    return _compare(specs, option_votes, ["exact"] * len(specs))


def classify_one(text, row, action, option_votes):
    specs = power_specs(text, row, action)
    return _compare(specs, option_votes, [action, action] + ["exact"] * (len(specs) - 2))
