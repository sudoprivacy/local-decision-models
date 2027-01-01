"""Offline comparison of a learned 'one lamp changes, one stays' scope reviewer.

The room planner must already have named both lamps and their complete states.
Only the scope model is selected here. The original direction, revision, timing,
room and sequence checks still run. There is no retry of a stopped plan.
"""

import home_base_contrast_preview as contrast
import home_base_pair_review as pair
from home_base_prepare import encoded, sha

VERSION = "home.offline.preserve-scope.v1"


def _supports(record, trace, models, scope, effects):
    room = pair.audit.coverage._input(record)
    text = record["text"]
    refs = pair.home._reference_spans(room.devices, text)
    if (
        len(refs) != 2
        or refs[0][2] == refs[1][2]
        or any(device.kind != "lamp" for _, _, device in refs)
        or pair.values._sources(room, text) != []
    ):
        return False
    votes, draft = pair.audit.checked_power_draft(room, text, trace, final_state=True)
    if (
        (votes[0], votes[-1]) != ("one", "named_now")
        or draft.route != "write"
        or len(draft.steps) != 1
        or len(draft.preserve) != 1
    ):
        return False
    device, operation = draft.steps[0]
    names = tuple(device.name for _, _, device in refs)
    mask = names.index(device) + 1
    if (
        operation not in ("on", "off")
        or votes[mask] != operation
        or votes[3 - mask] != "preserve"
        or draft.preserve != (names[2 - mask],)
    ):
        return False

    row = pair.direction.effects.encode(room, text)
    if pair._role(models["heads"]["scope"], row) != 3 - mask or pair._role(scope, row) != mask:
        return False

    def compare(head):
        (scores,) = pair.numbers.predict(head, [row])
        return pair.direction.compare(room, text, draft, scores)

    # An explicit counterproposal from the previous model is always a veto.
    return compare(models["power"]) in ("agree", "unconfirmed") and compare(effects) == "agree"


def bind(parent, select, opts, *, scope, effects):
    """Freeze the two updates for one experiment, preserving the parent selector."""
    models = opts["models"]
    previous = models["heads"]["scope"]
    reviewer = pair._restore(previous, *scope)
    verifier = pair._restore(models["power"], *effects)
    contrast._check_models(previous, reviewer)
    pair.direction.check_model(verifier)
    pin = sha(encoded([VERSION, parent, scope[1], effects[1]]))

    def choose(record, trace):
        selected, arms = select(record, trace)
        active = selected["models"]
        if not _supports(record, trace, active, reviewer, verifier):
            return selected, (*arms, False)
        heads = dict(active["heads"], scope=reviewer)
        return dict(selected, models=dict(active, heads=heads)), (*arms, True)

    return pin, choose
