"""Offline action and task readouts from the SAME four-row room forward.

Each quartet holds a lighting operation fixed, varying only its outer task.
The member scores describe the embedded operation, even when it was quoted.
Only immediate requests have a proposed change. No execution or scheduler API.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import home_base_lamp_exclusion as layout
import home_base_readout as ridge
import torch
from home_base_prepare import encoded, sha

VERSION = "home.offline.turn-roles.v1"
TASKS = ("now", "report", "later", "cancel")
ROLES = ("on", "off", "preserve")
HEADS = (
    tuple("task_" + k for k in TASKS)
    + tuple("member_" + k for k in ROLES)
    + tuple("versus_" + k for k in TASKS[1:])
)


@dataclass(frozen=True)
class Quartet:
    # Ordered by TASKS. Bind labels to specific input rows, not a mutable file offset.
    examples: tuple[layout.Example, ...]
    labels: tuple[tuple[str, str], ...]
    members: tuple[tuple[str, str], ...]


def freeze(groups, reserved, *, parent, catalog):
    if (
        not layout._pin(parent)
        or not layout._pin(catalog)
        or not 1 <= len(groups) <= ridge.MAX_TRAIN // (2 * len(TASKS))
        or not 1 <= len(reserved) <= ridge.MAX_ROWS
    ):
        raise ValueError("invalid_turn_design")
    seen, assignments = set(), {}

    def record(row):
        layout._validate(row)
        if row.binding in seen:
            raise ValueError("duplicate_turn_input")
        seen.add(row.binding)
        return row.binding, row.names, row.family

    design = []
    for group in groups:
        if type(group) is not Quartet or len(group.examples) != len(TASKS):
            raise ValueError("incomplete_turn_group")
        entries = [record(r) for r in group.examples]
        names = group.examples[0].names
        if (
            group.labels != tuple((r.binding, k) for r, k in zip(group.examples, TASKS, strict=True))
            or any(r.names != names for r in group.examples)
            or type(group.members) is not tuple
            or len(group.members) != 2
            or any(type(m) is not tuple or len(m) != 2 for m in group.members)
            or tuple(n for n, _ in group.members) != names
            or any(label not in ROLES for _, label in group.members)
            or all(label == "preserve" for _, label in group.members)
        ):
            raise ValueError("invalid_turn_group")
        for row, task in zip(group.examples, TASKS, strict=True):
            key = (task, tuple(y for _, y in group.members))
            if assignments.setdefault(row.family, key) != key:
                raise ValueError("conflicting_turn_family")
        design.append((entries, group.labels, group.members))
    held = [record(r) for r in reserved]
    if any(row.family in assignments for row in reserved):
        raise ValueError("overlapping_turn_family")
    return sha(encoded([VERSION, parent, catalog, design, held]))


def contract(design, head):
    if not layout._pin(design) or head not in HEADS:
        raise ValueError("invalid_turn_head")
    return sha(encoded([VERSION, design, TASKS, ROLES, head]))


def _inputs(frames):
    # Score each lamp with a single shared function. Swapping the two lamp
    # positions swaps the two inputs without giving the readout a preferred slot.
    hidden = torch.stack([f.hidden for f in frames])
    task = torch.cat((hidden[:, 0], hidden[:, 3]), dim=1)
    members = hidden[:, 1:3]
    contrast = members - members.flip(1)
    return task, torch.cat((members, contrast), dim=2).flatten(0, 1)


def train(groups, reserved, vectors, *, parent, catalog, design):
    if freeze(groups, reserved, parent=parent, catalog=catalog) != design:
        raise ValueError("changed_turn_design")
    frames = layout.frames([r for g in groups for r in g.examples], vectors)
    tasks, members = _inputs(frames)
    task_names = list(TASKS) * len(groups)
    roles = [role for g in groups for _ in TASKS for _, role in g.members]
    result = {}

    def fit(name, rows, labels, target):
        y = [int(label == target) for label in labels]
        result[name] = ridge.fit(rows, y, contract=contract(design, name))

    for task in TASKS:
        fit("task_" + task, tasks, task_names, task)
    for role in ROLES:
        fit("member_" + role, members, roles, role)
    # A separate, predeclared diagnostic: three balanced binary contrasts.
    for task in TASKS[1:]:
        ids = [j for j, label in enumerate(task_names) if label in ("now", task)]
        fit("versus_" + task, tasks[ids], [task_names[j] for j in ids], "now")
    return result


def _choice(scores, options):
    best = max(scores)
    return options[scores.index(best)] if scores.count(best) == 1 else None


@dataclass(frozen=True)
class Reading:
    binding: str
    design: str
    names: tuple[str, str]
    task: str | None
    members: tuple[str | None, str | None]
    contrasts: tuple[float, ...]


def predict(models, examples, vectors, *, design):
    if set(models) != set(HEADS) or len(examples) > ridge.MAX_ROWS // 2:
        raise ValueError("invalid_turn_models")
    frames = layout.frames(examples, vectors)
    tasks, members = _inputs(frames)
    columns = {}
    for head in HEADS:
        features = members if head.startswith("member_") else tasks
        columns[head] = models[head].margins(features, contract(design, head))

    def choose(prefix, labels, index):
        return _choice([columns[prefix + label][index] for label in labels], labels)

    return [
        Reading(
            f.binding,
            design,
            f.names,
            choose("task_", TASKS, i),
            tuple(choose("member_", ROLES, 2 * i + j) for j in range(2)),
            tuple(columns["versus_" + label][i] for label in TASKS[1:]),
        )
        for i, f in enumerate(frames)
    ]


def proposed(example, reading, *, design, mode="task"):
    """Return a local, non-executable interpretation or None. Never fill a missing role."""
    layout._validate(example)
    if (
        type(reading) is not Reading
        or not layout._pin(design)
        or reading.binding != example.binding
        or reading.names != example.names
        or reading.design != design
        or reading.task not in (*TASKS, None)
        or len(reading.members) != 2
        or any(k not in (*ROLES, None) for k in reading.members)
        or len(reading.contrasts) != len(TASKS) - 1
        or any(type(m) is not float or not math.isfinite(m) for m in reading.contrasts)
        or mode not in ("task", "contrasts", "agreement")
    ):
        raise ValueError("unbound_turn_reading")
    if mode != "contrasts" and reading.task != "now":
        return None
    if mode != "task" and min(reading.contrasts) <= 0:
        return None
    if None in reading.members or reading.members == ("preserve", "preserve"):
        return None
    return tuple(zip(example.names, reading.members, strict=True))


def would_withhold(plan, example, reading, *, design, mode="task"):
    """Assess the scoped two-light proposal. A false return grants no authority."""
    from home_base_room_service import _advice

    _advice(plan)
    steps, keep = plan["steps"], plan["preserve"]
    if (
        plan["route"] != "write"
        or len(steps) + len(keep) != 2
        or not steps
        or any(set(s) != {"device", "operation"} or s["operation"] not in ("on", "off") for s in steps)
    ):
        return False
    candidate = proposed(example, reading, design=design, mode=mode)
    observed = {s["device"]: s["operation"] for s in steps}
    observed.update((n, "preserve") for n in keep)
    if set(observed) != set(example.names):
        raise ValueError("wrong_turn_targets")
    return candidate is None or dict(candidate) != observed


def review_recording(models, vector, request, answer, text, source, *, parent, catalog, design, mode="task"):
    """Use the original session receipt. Never promote a timing handoff or a partial suggestion."""
    import home_base_mixed_provider as provider

    from ldm.home_base_yeelight import from_snapshot

    doc, plan = provider.office.session_advice(
        request, answer, text, source, catalog, parent, **provider.FLAGS
    )
    if answer["scope_batches"] or answer["batches"] not in (1, 2):
        raise ValueError("unexpected_turn_layout")
    if answer["batches"] == 2 and (
        plan["route"] not in ("mentor", "stop") or plan["steps"] or plan["preserve"]
    ):
        raise ValueError("unexpected_timed_action")
    room = from_snapshot(
        doc["room"], doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ()))
    )
    example = layout.identify(room, text)
    (reading,) = predict(models, [example], [vector], design=design)
    return reading, would_withhold(plan, example, reading, design=design, mode=mode)
