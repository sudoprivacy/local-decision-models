"""Audit a possible omitted lamp without supplying, editing or issuing any action.

Only an offline named power proposal with one step and one protected lamp can
qualify. These reviewers are trained on kind (both / keep / retract / inactive),
not on the indices of the lamps. Each member must pass its own role threshold.
"""

from copy import deepcopy
from dataclasses import dataclass

import home_base_release_audit as audit
import home_base_withdrawal_review as edits
from home_base_prepare import encoded, sha

VERSION = "home.offline.omitted-lamp.v1"


@dataclass(frozen=True, repr=False)
class Review:
    receipt: dict
    votes: tuple
    binding: str


def build(panel, *, single_objection=False):
    """Default to majority. The one-member ablation is for offline comparison."""
    if type(single_objection) is not bool:
        raise ValueError("invalid_omission_trial")
    edits._check(panel, edits.KIND_VERSION)
    designs = [m.withdrawal_design for m in panel]
    required = 1 if single_objection else 2

    def review(record, source):
        audit._validate_shape(source)
        audit.quantities.checked(record, source)
        room = edits._input(record)
        text = record["text"]
        draft = edits._decision(source["plan"])
        result = deepcopy(source)
        votes = ()
        if edits._candidate(room, text, draft) is not None:
            row = edits.numbers.encode(room, text)
            votes = tuple(edits.roles.choice(m.predict([row])[0]) for m in panel)
            if votes.count(edits.BOTH_ACTIONS) >= required:
                result["plan"].update(route="stop", steps=[], preserve=[], abstained="possible_missing_lamp")
                result.update(explicit_preserve=[], withdrawn=[])
                audit.quantities.checked(record, result)
        binding = sha(encoded([VERSION, designs, required, record, source, votes, result]))
        return Review(result, votes, binding)

    return review


def require_first_pass(record, source, trace, *, final_state):
    """Separate, stricter audit for pure two-lamp power plans.

    The general review pipeline may recover an individual operation when
    the first batch stops. Do not silently compare that arm as a direct
    first-pass decision. Keep the original source and measure the cost of
    withholding those recoveries before a separate loopback experiment.
    """
    audit._validate_shape(source)
    audit.quantities.checked(record, source)
    room = edits._input(record)
    text = record["text"]
    votes, draft = audit.checked_power_draft(room, text, trace, final_state=final_state)
    plan = source["plan"]
    if plan["inference_ms"] != trace["ms"]:
        raise ValueError("invalid_score_receipt")
    result = deepcopy(source)
    proposal = edits._decision(plan)
    if proposal.route == "write":
        if edits._candidate(room, text, proposal, include_pairs=True) is None:
            raise ValueError("not_a_named_power_plan")
        if proposal != draft:
            if draft.route != "stop" or len(proposal.steps) != 1:
                raise ValueError("inconsistent_reviewed_write")
            ((target, operation),) = proposal.steps
            names = [d.name for d in edits.h._references(room, text)]
            if votes[1 + names.index(target)] != operation:
                raise ValueError("unscored_recovered_operation")
            result["plan"].update(route="stop", steps=[], preserve=[], abstained="first_pass_stopped")
            result.update(explicit_preserve=[], withdrawn=[])
            audit.quantities.checked(record, result)
    binding = sha(encoded([VERSION, "first_pass", final_state, record, source, trace, result]))
    return Review(result, votes, binding)
