"""Compare final member roles with explicit partial edits on frozen 9B room features.

Only the synthetic training groups contain labels. Both readouts consume the
same four rows, never a second model response. Neither can issue an action.
"""

from __future__ import annotations

from dataclasses import dataclass

import home_base_turn_roles as turns
from home_base_prepare import encoded, sha

VERSION = "home.offline.partial-edits.v1"
TASKS = turns.TASKS
ROLES = turns.ROLES + ("withdraw",)
SCOPES = ("both", "preserve", "withdraw")
HEADS = (
    tuple("task_" + k for k in TASKS)
    + tuple("flat_" + k for k in ROLES)
    + tuple("scope_" + k for k in SCOPES)
    + ("first_active", "member_on")
)


@dataclass(frozen=True)
class Edits:
    full: turns.Quartet
    hold: turns.layout.Example
    drop: turns.layout.Example
    # Each row binds the unchanged target and the surviving operation to its prompt.
    labels: tuple[tuple[str, str, str, str], ...]


def _expanded(plain, edits):
    for group in plain:
        for sample, task in zip(group.examples, TASKS, strict=True):
            yield sample, task, tuple(value for _, value in group.members)
    for edit in edits:
        yield from _expanded([edit.full], ())
        for example, (_, active, power, role) in zip((edit.hold, edit.drop), edit.labels, strict=True):
            yield example, "now", tuple(power if name == active else role for name in example.names)


def freeze(plain, edits, reserved, *, parent, catalog):
    if (
        not edits
        or 4 * len(plain) + 6 * len(edits) > turns.ridge.MAX_TRAIN // 2
        or any(type(item) is not Edits for item in edits)
    ):
        raise ValueError("invalid_edit_group_count")
    base = turns.freeze([*plain, *(e.full for e in edits)], reserved, parent=parent, catalog=catalog)
    for e in edits:
        names = e.full.examples[0].names
        for sample in (e.hold, e.drop):
            turns.layout._validate(sample)
        if (
            type(e.labels) is not tuple
            or len(e.labels) != 2
            or any(type(row) is not tuple or len(row) != 4 for row in e.labels)
            or e.hold.names != names
            or e.drop.names != names
            or any(role not in ("on", "off") for _, role in e.full.members)
        ):
            raise ValueError("invalid_edit_group")
        active = e.labels[0][1]
        if active not in names:
            raise ValueError("unknown_surviving_lamp")
        action = dict(e.full.members)[active]
        if e.labels != (
            (e.hold.binding, active, action, "preserve"),
            (e.drop.binding, active, action, "withdraw"),
        ):
            raise ValueError("inconsistent_edit_labels")
    seen, families, training = {r.binding for r in reserved}, {}, []
    held = {r.family for r in reserved}
    for r, task, roles in _expanded(plain, edits):
        if r.binding in seen or r.family in held:
            raise ValueError("overlapping_edit_split")
        seen.add(r.binding)
        if families.setdefault(r.family, (task, roles)) != (task, roles):
            raise ValueError("conflicting_edit_roles")
        training.append((r.binding, r.names, r.family, task, roles))
    return sha(encoded([VERSION, base, training]))


def contract(design, head):
    if not turns.layout._pin(design) or head not in HEADS:
        raise ValueError("invalid_edit_contract")
    return sha(encoded([VERSION, design, TASKS, ROLES, SCOPES, head]))


def train(plain, edits, reserved, vectors, *, parent, catalog, design):
    """Fit both comparisons. Only immediate turns supervise how many lamps to change."""
    if freeze(plain, edits, reserved, parent=parent, catalog=catalog) != design:
        raise ValueError("changed_edit_design")
    examples, labels, pairs = zip(*_expanded(plain, edits), strict=True)
    global_rows, lamps = turns._inputs(turns.layout.frames(examples, vectors))
    roles = [k for pair in pairs for k in pair]
    models = {}

    def fit(name, rows, targets):
        models[name] = turns.ridge.fit(rows, [int(y) for y in targets], contract=contract(design, name))

    for task in TASKS:
        fit("task_" + task, global_rows, [t == task for t in labels])
    for role in ROLES:
        fit("flat_" + role, lamps, [value == role for value in roles])
    powered = [i for i, y in enumerate(roles) if y in ("on", "off")]
    fit("member_on", lamps[powered], [roles[i] == "on" for i in powered])
    immediate = [i for i, t in enumerate(labels) if t == "now"]
    scopes = {i: next((y for y in pairs[i] if y in SCOPES[1:]), "both") for i in immediate}
    for scope in SCOPES:
        fit("scope_" + scope, global_rows[immediate], [scopes[i] == scope for i in immediate])
    partial = [i for i in immediate if scopes[i] != "both"]
    fit("first_active", global_rows[partial], [pairs[i][0] in ("on", "off") for i in partial])
    return models


@dataclass(frozen=True)
class Reading:
    binding: str
    design: str
    names: tuple[str, str]
    task: str | None
    flat: tuple[str | None, str | None]
    scope: str | None
    first_active: bool | None
    powers: tuple[str | None, str | None]


def predict(models, examples, vectors, *, design):
    if set(models) != set(HEADS) or len(examples) > turns.ridge.MAX_ROWS // 2:
        raise ValueError("invalid_edit_models")
    frames = turns.layout.frames(examples, vectors)
    global_rows, lamps = turns._inputs(frames)
    columns = {}
    for head in HEADS:
        x = lamps if head.startswith("flat_") or head == "member_on" else global_rows
        columns[head] = models[head].margins(x, contract(design, head))

    def which(prefix, choices, i):
        return turns._choice([columns[prefix + label][i] for label in choices], choices)

    def sign(x, positive, negative):
        return None if x == 0 else positive if x > 0 else negative

    return [
        Reading(
            f.binding,
            design,
            f.names,
            which("task_", TASKS, i),
            tuple(which("flat_", ROLES, 2 * i + k) for k in (0, 1)),
            which("scope_", SCOPES, i),
            sign(columns["first_active"][i], True, False),
            tuple(sign(columns["member_on"][2 * i + k], "on", "off") for k in (0, 1)),
        )
        for i, f in enumerate(frames)
    ]


def roles(example, reading, *, design, mode):
    """Return a non-executable interpretation. Never conflate a withdrawal with a hold."""
    turns.layout._validate(example)
    if (
        type(reading) is not Reading
        or not turns.layout._pin(design)
        or (reading.design, reading.binding, reading.names) != (design, example.binding, example.names)
        or reading.task not in (*TASKS, None)
        or reading.scope not in (*SCOPES, None)
        or (reading.first_active is not None and type(reading.first_active) is not bool)
        or type(reading.flat) is not tuple
        or type(reading.powers) is not tuple
        or len(reading.flat) != 2
        or len(reading.powers) != 2
        or any(y not in (*ROLES, None) for y in reading.flat)
        or any(y not in ("on", "off", None) for y in reading.powers)
        or mode not in ("flat", "structured")
    ):
        raise ValueError("invalid_edit_reading")
    if reading.task != "now":
        return ()
    if mode == "flat":
        result = reading.flat
    elif reading.scope == "both":
        result = reading.powers
    elif reading.scope is None or reading.first_active is None:
        return ()
    elif reading.first_active:
        result = (reading.powers[0], reading.scope)
    else:
        result = (reading.scope, reading.powers[1])
    if None in result or not any(v in ("on", "off") for v in result):
        return ()
    return tuple(zip(reading.names, result, strict=True))


def would_withhold(plan, example, reading, *, design):
    """Review two named lamps, including a missing second step. Cannot supply or edit a plan."""
    from home_base_room_service import _advice

    _advice(plan)
    if plan["route"] != "write" or any(s["operation"] not in ("on", "off") for s in plan["steps"]):
        return False
    proposed = roles(example, reading, design=design, mode="structured")
    observed = {s["device"]: s["operation"] for s in plan["steps"]}
    observed.update((name, "preserve") for name in plan["preserve"])
    if set(observed) - set(example.names):
        raise ValueError("unexpected_edit_device")
    # A retraction and an explicit hold have different meanings. Neither
    # authorizes changing that lamp in this turn. Only compare effects here,
    # after measuring the finer roles independently.
    effects = {n: "preserve" if r == "withdraw" else r for n, r in proposed}
    return not effects or effects != observed


def restore(directory, pins, *, design):
    """Read private checkpoints against a caller-pinned set. No implicit fallback to another run."""
    import home_base_readout_pack as pack

    if (
        not turns.layout._pin(design)
        or type(pins) is not dict
        or set(pins) != set(HEADS)
        or not all(turns.layout._pin(p) for p in pins.values())
        or directory.is_symlink()
        or not directory.is_dir()
    ):
        raise ValueError("invalid_edit_checkpoints")
    models = {}
    for head in HEADS:
        target = directory / (head + ".private.safetensors")
        model = pack.restore(target, pins[head], contract(design, head))
        if model.weight.numel() != 2 * turns.layout.WIDTH:
            raise ValueError("invalid_edit_width")
        models[head] = model
    return models


def review_intent(plan, example, reading, *, design, opinion, expected):
    """Review the same two-lamp power plan against a separate do-versus-report opinion."""
    import math

    import home_base_delegation_readout as intent

    if would_withhold(plan, example, reading, design=design):
        return True
    if plan["route"] != "write" or any(s["operation"] not in ("on", "off") for s in plan["steps"]):
        return False
    if (
        type(opinion) is not intent.Opinion
        or not turns.layout._pin(expected)
        or opinion.contract != expected
        or opinion.binding != example.binding
        or type(opinion.margin) is not float
        or not math.isfinite(opinion.margin)
    ):
        raise ValueError("unbound_edit_intent")
    return opinion.margin <= 0
