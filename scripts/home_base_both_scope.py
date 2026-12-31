"""Choose the local scope reviewers before checking a complete two-light draft.

Experimental and advice only. All decisions still go through the full review.
The selector cannot supply a device, change a vote or retry a stopped plan.
"""

from itertools import combinations

import home_base_contrast_preview as baseline
import home_base_pair_review as pair
from home_base_prepare import encoded, sha

VERSION = "home.offline.both-power-scope.v1"


def _applicable(record, trace, panel):
    room = pair.audit.coverage._input(record)
    text = record["text"]
    refs = pair.home._reference_spans(room.devices, text)
    if (
        len(refs) != 2
        or refs[0][2] == refs[1][2]
        or any(d.kind != "lamp" for _, _, d in refs)
        or pair.values._sources(room, text) != []
    ):
        return False
    votes, draft = pair.audit.checked_power_draft(room, text, trace, final_state=True)
    if (
        votes[0] != "pair"
        or votes[-1] != "named_now"
        or any(op not in ("on", "off") for op in votes[1:3])
        or draft.route != "write"
        or draft.preserve
        or tuple(sorted(draft.steps))
        != tuple(sorted((ref[2].name, op) for ref, op in zip(refs, votes[1:3], strict=True)))
    ):
        return False
    row = pair.numbers.encode(room, text)
    return all(pair._role(head, row) == pair.numbers.roles.BOTH for head in panel)


def bind(parent, select, opts, checkpoints):
    """Pin three separately trained scope models to their original vocabularies."""
    if type(checkpoints) is not tuple or len(checkpoints) != 3:
        raise ValueError("expected_three_scope_updates")
    models = opts["models"]
    bases = (models["heads"]["scope"], *models["scope"][:2])
    panel = tuple(pair._restore(base, *weight) for base, weight in zip(bases, checkpoints, strict=True))
    if len({x[1] for x in checkpoints}) != 3 or any(getattr(m, "revision_only", False) for m in panel):
        raise ValueError("invalid_scope_updates")
    for a, b in combinations((*panel, models["scope"][2]), 2):
        baseline._check_models(a, b)
    pin = sha(encoded([VERSION, parent, [digest for _, digest in checkpoints]]))

    def choose(record, trace):
        selected, arms = select(record, trace)
        if not _applicable(record, trace, panel):
            return selected, (*arms, False)
        active = selected["models"]
        baseline._check_models(panel[1], active["scope"][2])
        baseline._check_models(panel[2], active["scope"][2])
        heads = dict(active["heads"], scope=panel[0])
        updated = dict(active, heads=heads, scope=(panel[1], panel[2], active["scope"][2]))
        return dict(selected, models=updated), (*arms, True)

    return pin, choose
