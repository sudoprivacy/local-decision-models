"""Measure single-contact sensitivity to batch shape without choosing an operation.

The layout probes are private diagnostics. Repeated and mixed rows must never
enter a planner, generate a receipt or be used to vote an action through.
"""

from copy import deepcopy
from dataclasses import dataclass

import home_base_contact_alias as alias
from home_base_prepare import encoded, sha
from home_base_score import score_batch


@dataclass(frozen=True)
class Stability:
    question: str
    experiment: str
    identical_repeat: bool
    changed_choice: tuple[str, ...]
    changed_distribution: tuple[str, ...]
    worst_delta: float
    duplicate_disagreement: bool


def layouts(room, text, companion_room, companion_text):
    """Keep the exact same role row while varying position, count and context."""
    route, named, role, review = alias.questions(room, text)
    companion = alias.questions(companion_room, companion_text)
    variants = (
        ("three", [route, role, review], 1),
        ("four", [route, named, role, review], 2),
        ("swap4", [route, role, named, review], 1),
        ("copy4", [route, role, role, review], 1),
        ("copy4b", [route, role, review, review], 1),
        ("first3", [role, route, review], 0),
        ("last3", [route, review, role], 2),
        ("long3", [companion[0], role, companion[-1]], 1),
        ("long4", [companion[0], role, role, companion[-1]], 1),
        ("solo", [role], 0),
        ("twins", [role, role], 0),
        ("trio", [role, role, role], 1),
        ("short3", [route, role, role], 1),
        ("again4", [route, named, role, review], 2),
        ("again3", [route, role, review], 1),
    )
    return [(name, [deepcopy(row) for row in batch], slot) for name, batch, slot in variants]


def measure(room, text, companion_room, companion_text, traces):
    """Rebuild every probability vector and compare against the three-row baseline.

    The actual padded width has to be measured at the model, not inferred
    from the number of characters in a probe called "long" or "short".
    """
    expected = layouts(room, text, companion_room, companion_text)
    if type(traces) is not list or len(traces) != len(expected):
        raise ValueError("incomplete_layout_run")
    target = encoded(expected[0][1][1])
    vectors, choices, votes = {}, {}, {}
    duplicate_disagreement = False
    for (name, rows, slot), entry in zip(expected, traces, strict=True):
        if type(entry) is not dict or set(entry) != {"name", "trace"} or entry["name"] != name:
            raise ValueError("unexpected_layout_order")
        tr = entry["trace"]
        if type(tr) is not dict or set(tr) != {"votes", "h", "ms"} or type(tr["votes"]) is not list:
            raise ValueError("invalid_layout_trace")
        if len(tr["votes"]) != len(rows) or not all(
            type(v) is list and len(v) == 2 and type(v[1]) is list for v in tr["votes"]
        ):
            raise ValueError("invalid_layout_votes")
        probs = [v[1] for v in tr["votes"]]
        checked = score_batch(rows, lambda _, p=probs, t=tr["ms"]: (p, t), turn_review=len(rows) == 4)
        if checked != tr or encoded(rows[slot]) != target:
            raise ValueError("mismatched_layout_score")
        votes[name] = checked["votes"]
        choices[name], vectors[name] = votes[name][slot]
        for row, (choice, _) in zip(rows, votes[name], strict=True):
            if encoded(row) == target and choice != choices[name]:
                duplicate_disagreement = True
    reference = vectors["three"]
    return Stability(
        question=sha(target),
        experiment=sha(encoded(traces)),
        identical_repeat=votes["three"] == votes["again3"] and votes["four"] == votes["again4"],
        changed_choice=tuple(k for k, c in choices.items() if c != choices["three"]),
        changed_distribution=tuple(k for k, v in vectors.items() if v != reference),
        worst_delta=max(abs(a - b) for v in vectors.values() for a, b in zip(v, reference, strict=True)),
        duplicate_disagreement=duplicate_disagreement,
    )
