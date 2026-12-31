"""Local attribution of errors in a delayed-power proposal. No execution interface.

Record after the planner returns. A trace can explain a rejection, never
turn a withheld suggestion into a plan. Store rows only in private storage.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

import home_base_delay_audit as audit
import home_base_delay_local as local
from home_base_prepare import encoded, sha


@dataclass(frozen=True)
class Source:
    """Trusted capture parameters of the unscreened dual planner."""

    parent: str
    training: str
    digest: str
    catalog_pin: str
    contrast: bool

    def verify(self, groups, text, raw):
        if not all(audit._digest(v) for v in (self.parent, self.training, self.digest, self.catalog_pin)):
            raise ValueError("invalid_delay_source")
        contract = local.learn.contract(self.parent, self.training, "dual", self.contrast)
        checks = [sha(json.dumps(group, sort_keys=True, ensure_ascii=False).encode()) for group in groups]
        binding = sha(
            encoded([local.VERSION, contract, self.digest, self.catalog_pin, text, checks, raw["proposals"]])
        )
        if raw["request_binding"] != binding:
            raise ValueError("wrong_delay_binding")


def _questions(catalog, text):
    original, canon = local.spellings(catalog, local.rooms._registered_names(catalog), text)

    def members(view):
        return local.roles._layout(view.room, view.text)[0][1:-1]

    groups = [local.scope.questions(original.room, original.text)[:2], members(original)]
    if original.text != canon.text:
        groups.append(members(canon))
    return groups, original, canon


def observe(catalog, text, raw, batch, probabilities):
    """Bind the three groups of winners to the *actual*, unscreened dual batch."""
    audit._record(raw, set(), reviewed=False)
    groups, _, _ = _questions(catalog, text)

    def recorded(rows):
        if batch != rows:
            raise ValueError("wrong_delay_questions")
        return probabilities, raw["inference_ms"]

    answers = local._bundle(groups, recorded)
    picked = [[code for code, _ in group["votes"]] for group in answers]
    if len(picked) == 2:
        picked.append([])
    row = [raw["request_binding"], *picked]
    return [row, sha(encoded(row))]


def _check(catalog, text, raw, observation, source):
    audit._record(raw, set(), reviewed=False)
    groups, orig, canon = _questions(catalog, text)
    source.verify(groups, text, raw)
    if (
        type(observation) is not list
        or len(observation) != 2
        or type(observation[0]) is not list
        or len(observation[0]) != 4
        or observation[0][0] != raw["request_binding"]
        or observation[1] != sha(encoded(observation[0]))
    ):
        raise ValueError("invalid_delay_observation")
    _, scope, named, aliases = observation[0]
    if len(groups) == 2:
        groups.append([])
    for rows, votes in zip(groups, (scope, named, aliases), strict=True):
        if (
            type(votes) is not list
            or len(rows) != len(votes)
            or any(
                choice is not None and choice not in row["codes"]
                for row, choice in zip(rows, votes, strict=True)
            )
        ):
            raise ValueError("invalid_delay_votes")
    for key, votes in (("original", named), ("canonical", aliases or named)):
        expected = None
        if raw["eligible"]:
            proposal = local._plan(orig, canon, tuple(catalog["registered_rooms"]), votes)
            if proposal is not None:
                (step,) = proposal.steps
                expected = (step.target, step.action, step.value, *sorted(proposal.preserve))
        if expected != audit._plan(raw["proposals"][key]):
            raise ValueError("inconsistent_delay_votes")
    return scope, aliases or named, canon


def diagnose(catalog, text, raw, observation, expected, *, source):
    """Attribute one canonical result without exposing a device or an alternative plan.

    The first two answers are direct 9B choices. Eligibility comes from the
    trained readout over both hidden states. It need not equal either answer.
    """
    scope, votes, canonical = _check(catalog, text, raw, observation, source)
    names = canonical.names
    goal = audit._plan(expected) if expected is not None else None
    if expected is not None and (
        goal is None
        or {goal[0], *goal[3:]} != set(names)
        or goal[2] != local.roles.seconds(canonical.room, canonical.text)
    ):
        raise ValueError("unbound_delay_goal")
    plan = audit._plan(raw["proposals"]["canonical"])
    outcome = audit._outcome(goal, plan)
    stage = "proposed" if plan else "scope" if not raw["eligible"] else "members_or_binding"
    result = Counter({("outcome", outcome, stage): 1, ("purpose", outcome, scope[1]): 1})
    result["binary", outcome, scope[0]] += 1
    # One apparent power vote is common even for a negative example. Count
    # this pattern without assembling a plan when scope rejects the request.
    if stage == "scope":
        changed = [v for v in votes if v != "preserve"]
        shape = len(changed) == 1 and changed[0] in ("on", "off")
        result["withheld", outcome, "power_shape" if shape else "other_shape"] += 1
    if goal:
        desired = [goal[1].removeprefix("delay_") if n == goal[0] else "preserve" for n in names]
        result["members", stage, "match" if desired == votes else "mismatch"] += 1
    return result
