"""Offline evaluation of *proposed* lamp families in an authenticated room export.

A shared spelling is a candidate for a language experiment only. It proves
neither physical membership nor permission. No firmware group, site binding,
command or scheduler interface is created here.
"""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass

import home_base_release_audit as audit
from home_base_lamp_family import Family as Family
from home_base_lamp_family import _candidates as _candidates
from home_base_lamp_family import _find
from home_base_prepare import encoded, sha

from ldm import home_base as h
from ldm.home_base_scope import target_conflict

VERSION = "home.lamp_set.preview.v1"


@dataclass(frozen=True, repr=False)
class Preview:
    decision: h.Decision
    binding: str
    reason: str | None = None


def project(record, *, shared_endings=False):
    """None leaves the normal planner in charge. Ambiguity must stop the request."""
    room = audit.coverage._input(record)
    family = _find(room, record["text"], record["registered_rooms"], shared_endings=shared_endings)
    if family is None:
        return None
    devices = []
    for row in record["snapshot"]["devices"]:
        if (row.get("display_name") or row["label"]) in family.members:
            if not any(d["label"] == family.alias for d in devices):
                devices.append(dict(label=family.alias, product_type=3, state={}))
        else:
            if row["label"] == family.alias:
                raise ValueError("ambiguous_lamp_set")
            devices.append(deepcopy(row))
    projected = deepcopy(record)
    projected["snapshot"] = {"devices": devices}
    logical = audit.coverage._input(projected)
    refs = h._references(logical, record["text"])
    if family.alias not in {d.name for d in refs} or any(d.kind != "lamp" for d in refs) or len(refs) > 2:
        raise ValueError("unsupported_lamp_set_scope")
    return family, projected


def question(record, family, role):
    context = {
        "房间": record["room"],
        "用户原话": record["text"],
        "点名对象": {family.alias: "灯组"},
        "组内登记名称": list(family.members),
    }
    prompt, options = {
        "write": (
            "现在是否要操作这个灯组的所有成员？只指其中某个位置、单个成员、其他房间或无法确定时不要操作。",
            ["本房间整组一起操作", "不操作或只指部分灯，无法确定"],
        ),
        "preserve": (
            "是否明确要求保持这一整组灯不变，并且立即操作本房间中的其他灯？",
            ["保持整组不变，操作其他灯", "没有这个要求或无法确定"],
        ),
        "read": ("是否只查询本房间这一整组灯的状态？", ["只查询整组", "部分成员、其他要求或不确定"]),
    }[role]
    return context, dict(kind="choice", question=prompt, options=options)


def complement_questions(context):
    """Check the complement in both directions, sharing no draft or device states."""
    return [
        (
            deepcopy(context),
            dict(
                kind="choice",
                question="用户明确要求改变本房间中没点名的其余灯了吗？",
                options=["改变其余所有灯，这一组不动", "只说了这一组或其中几盏，没有要求改变其余所有灯"],
            ),
        ),
        (
            deepcopy(context),
            dict(
                kind="choice",
                question="用户原话中，哪部分灯被要求操作？",
                options=["改这组灯或其中一部分", "整组都保留，只改变其他所有灯"],
            ),
        ),
    ]


def _confirmed(scores, positive=0):
    if (
        type(scores) not in (list, tuple)
        or len(scores) != 2
        or not all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in scores)
        or not math.isclose(sum(scores), 1, abs_tol=1e-4)
    ):
        raise ValueError("invalid_scope_scores")
    return scores[positive] > scores[1 - positive]


def _expand(record, family, plan):
    def members(name):
        return family.members if name == family.alias else (name,)

    result = h.Decision(
        plan.route,
        tuple((m, op) for name, op in plan.steps for m in members(name)),
        tuple(m for name in plan.preserve for m in members(name)),
    )
    room = audit.coverage._input(record)
    args = audit.quantities.preview.amounts(room, record["text"])
    return audit.coverage._checked(
        result, {d.name: d for d in room.devices}, args.text if args else record["text"]
    )


def review(record, submit, score, *, shared_endings=False):
    """Evaluate privately with the sealed planner and a separate local scope vote.

    Stop on ambiguous projections. Malformed model output raises rather than
    falling through to an unrestricted alternative. Bind even denied decisions
    to the original catalog, not just to the shared alias.
    """
    record = deepcopy(record)
    evidence = [VERSION, record]

    def finish(plan, reason=None):
        return Preview(plan, sha(encoded([*evidence, asdict(plan), reason])), reason)

    stopped = h.Decision("stop")
    try:
        projection = project(record, shared_endings=shared_endings)
    except ValueError as exc:
        if str(exc) not in {
            "ambiguous_lamp_count",
            "unknown_lamp_member",
            "ambiguous_lamp_set",
            "unsupported_lamp_set_scope",
        }:
            raise
        return finish(stopped, str(exc))
    if projection is None:
        return None
    family, logical = projection
    result = submit(deepcopy(logical))
    receipt = result.receipt
    audit._validate_shape(receipt)
    if receipt["plan"]["mode"] != "advice" or receipt["plan"]["executed"] is not False:
        raise ValueError("advice_required")
    plan = audit.quantities.checked(logical, receipt)
    evidence.extend([asdict(family), logical, result.binding, receipt])
    if plan.route in ("stop", "mentor"):
        return finish(plan)
    refs = {d.name for d in h._references(audit.coverage._input(logical), record["text"])}
    choice = result.trace["votes"][0][0]
    targets = {n for n, _ in plan.steps} | set(plan.preserve)
    if plan.route == "write" and choice in ("others/on", "others/off"):
        if (
            plan.preserve != (family.alias,)
            or refs != {family.alias}
            or set(plan.steps)
            != {
                (d.name, choice.split("/")[1])
                for d in audit.coverage._input(logical).devices
                if d.kind == "lamp" and d.name != family.alias
            }
        ):
            return finish(stopped, "lamp_set_scope_mismatch")
    elif (
        choice not in (("one", "pair") if plan.route == "write" else ("read",))
        or plan.route not in ("read", "write")
        or targets != refs
    ):
        return finish(stopped, "lamp_set_scope_mismatch")
    role = "preserve" if family.alias in plan.preserve else plan.route
    questions = [question(record, family, role)]
    positive = [0]
    if choice in ("others/on", "others/off"):
        questions.extend(complement_questions(questions[0][0]))
        positive.extend([0, 1])
    vectors, ms = score(deepcopy(questions))
    if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0 or len(vectors) != len(questions):
        raise ValueError("invalid_scope_result")
    evidence.extend([questions, vectors, ms])
    # The two complement votes deliberately reverse the positive option.
    votes = [_confirmed(row, index) for row, index in zip(vectors, positive, strict=True)]
    if not all(votes):
        return finish(stopped, "lamp_set_scope_unconfirmed")
    expanded = _expand(record, family, plan)
    conflict = target_conflict(
        audit.coverage._input(record), record["text"], expanded, tuple(record["registered_rooms"])
    )
    if conflict:
        return finish(stopped, conflict)
    return finish(expanded)
