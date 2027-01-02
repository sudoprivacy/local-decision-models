"""Offline same-forward comparison of action content and immediate authorization *language*.

The route means what the speaker requested. It confers no authority. Neither
fitted arm is wired to an employee session, scheduler, or transport.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import home_base_plan_frames as frames
import home_base_readout as ridge
import torch
from home_base_prepare import encoded, sha

from ldm import home_base as home

VERSION = "home.offline.content-plan.v1"
ARMS = ("immediate", "described")
ROUTES = ("one", "pair", "read", "mentor", "stop")
MEASURED = ("brightness", "position", "kelvin")


@dataclass(frozen=True, repr=False)
class Example:
    frame: frames.Frame
    goal: str
    roles: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class Prediction:
    binding: str
    contract: str
    route: str | None
    roles: tuple[str | None, ...]


def _pin(s):
    return type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _check_frame(f):
    if (
        type(f) is not frames.Frame
        or not all(_pin(x) for x in (f.binding, f.catalog, f.family))
        or not all(type(field) is tuple for field in (f.names, f.kinds, f.choices))
        or not 1 <= len(f.names) <= 2
        or len(f.names) != len(set(f.names))
        or len(f.names) != len(f.kinds)
        or len(f.names) != len(f.choices)
        or not all(k in home.KINDS for k in f.kinds)
        or any(
            type(c) is not tuple
            or not 2 <= len(c) <= 20
            or not all(type(s) is str for s in c)
            or len(c) != len(set(c))
            or "stop" not in c
            for c in f.choices
        )
    ):
        raise ValueError("invalid_plan_frame")


def symbol(code):
    # Keep contact indices separate. Units are learned without memorizing each value.
    prefix = code.partition(":")[0]
    return prefix if prefix in MEASURED else code


def _ground(choice, options):
    candidates = [s for s in options if symbol(s) == choice]
    return candidates[0] if len(candidates) == 1 else None


def _labels(example, arm):
    f, goal, roles = example.frame, example.goal, example.roles
    if (
        type(roles) is not tuple
        or len(roles) != len(f.names)
        or goal not in ("read", "write", "stop", "mentor")
        or any(
            c not in choices or c == "stop" or _ground(symbol(c), choices) != c
            for c, choices in zip(roles, f.choices, strict=True)
        )
    ):
        raise ValueError("invalid_content_annotation")
    active = [c for c in roles if c != "preserve"]
    reads = {c in ("lux", "status", "motion") for c in active}
    if (
        len(reads) != 1
        or (goal in ("read", "write") and (goal == "read") not in reads)
        or ("run" in active and len(roles) != 1)
    ):
        raise ValueError("inconsistent_content_annotation")
    if goal == "write":
        goal = "pair" if len(active) == 2 else "one"
    if arm == "immediate" and goal in ("stop", "mentor"):
        return goal, ("stop",) * len(roles)
    return goal, tuple(map(symbol, roles))


def freeze(training, reserved, *, parent, arm):
    """Bind both splits before fitting. No answers or features for the reserved rooms."""
    if (
        not _pin(parent)
        or arm not in ARMS
        or type(training) is not tuple
        or type(reserved) is not tuple
        or not 2 <= len(training) <= ridge.MAX_TRAIN
        or not 1 <= len(reserved) <= ridge.MAX_ROWS
        or any(type(x) is not Example for x in training)
    ):
        raise ValueError("invalid_plan_split")
    train = tuple(x.frame for x in training)
    for f in train + reserved:
        _check_frame(f)
    if (
        sum(len(f.names) for f in train) > ridge.MAX_TRAIN
        or len({f.binding for f in train + reserved}) != len(train) + len(reserved)
        or {f.family for f in train} & {f.family for f in reserved}
        or {f.catalog for f in train} & {f.catalog for f in reserved}
    ):
        raise ValueError("invalid_plan_partition")
    for example in training:
        _labels(example, arm)
    return sha(
        encoded(
            [
                VERSION,
                frames.VERSION,
                parent,
                arm,
                [astuple(e) for e in training],
                [astuple(f) for f in reserved],
            ]
        )
    )


def _matrices(examples, vectors):
    if type(vectors) is not tuple or not examples or len(vectors) != len(examples):
        raise ValueError("missing_frame_vectors")
    routes, slots = [], []
    width = None
    for f, (binding, values) in zip(examples, vectors, strict=True):
        _check_frame(f)
        if binding != f.binding:
            raise ValueError("wrong_vector_binding")
        x = ridge._matrix(values, 4, width)
        width = x.shape[1]
        if len(x) != len(f.names) + 2 or width > ridge.MAX_WIDTH // 2:
            raise ValueError("wrong_plan_layout")
        routes.append(torch.cat((x[0], x[-1])))
        slots.extend(x[1:-1])
    return torch.stack(routes), torch.stack(slots)


def _fit(rows, labels, contract):
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError("missing_training_contrast")
    return {k: ridge.fit(rows, [int(y == k) for y in labels], contract=contract) for k in classes}


def train(training, reserved, vectors, *, parent, arm, contract):
    if freeze(training, reserved, parent=parent, arm=arm) != contract:
        raise ValueError("plan_training_changed")
    route_x, role_x = _matrices(tuple(e.frame for e in training), vectors)
    routes, roles = zip(*(_labels(e, arm) for e in training), strict=True)
    return _fit(route_x, routes, contract), _fit(role_x, [s for row in roles for s in row], contract)


def _winners(heads, rows, contract):
    if type(heads) is not dict or len(heads) < 2 or any(type(k) is not str for k in heads):
        raise ValueError("missing_plan_heads")
    center = next(iter(heads.values())).center
    if any(h.contract != contract or not torch.equal(h.center, center) for h in heads.values()):
        raise ValueError("mixed_plan_heads")
    weights = torch.stack([h.weight for h in heads.values()], dim=1)
    bias = torch.tensor([h.intercept for h in heads.values()], dtype=torch.float64)
    scores = ridge._normalize(ridge._matrix(rows, ridge.MAX_ROWS, len(center)), center) @ weights + bias
    if not scores.isfinite().all().item():
        raise ValueError("invalid_plan_scores")
    keys = tuple(heads)
    top = scores.topk(2, dim=1)
    return [
        keys[k] if first > second else None
        for (first, second), (k, _) in zip(top.values.tolist(), top.indices.tolist(), strict=True)
    ]


def predict(model, cases, vectors, *, contract):
    """Classify before consulting the legal options. Never fall back to a runner-up."""
    if (
        not _pin(contract)
        or type(cases) is not tuple
        or not 1 <= len(cases) <= ridge.MAX_ROWS // 2
        or not set(model[0]) <= set(ROUTES)
    ):
        raise ValueError("invalid_plan_inference")
    route_x, role_x = _matrices(cases, vectors)
    routes = _winners(model[0], route_x, contract)
    roles = iter(_winners(model[1], role_x, contract))
    return tuple(
        Prediction(f.binding, contract, route, tuple(_ground(next(roles), opts) for opts in f.choices))
        for f, route in zip(cases, routes, strict=True)
    )


def resolve(room, text, prediction, *, contract):
    """Rebuild bindings and reuse all-or-nothing validation of the proposed plan."""
    frame = frames.identify(room, text)
    if (
        type(prediction) is not Prediction
        or not _pin(contract)
        or prediction.contract != contract
        or prediction.binding != frame.binding
        or prediction.route not in (*ROUTES, None)
        or type(prediction.roles) is not tuple
        or len(prediction.roles) != len(frame.names)
        or any(
            c is not None and (c not in opts or _ground(symbol(c), opts) != c)
            for c, opts in zip(prediction.roles, frame.choices, strict=True)
        )
    ):
        raise ValueError("wrong_content_prediction")
    return home.resolve(room, text, (prediction.route, *prediction.roles))


# A task is a statement about the current speaker, separate from the actions
# mentioned in the utterance. These heads can veto but cannot supply a plan.
TASKS = ("direct", "adopt", "report", "format", "decline", "cancel", "later")


@dataclass(frozen=True, repr=False)
class Purpose:
    binding: str
    contract: str
    task: str | None
    timing: str | None


def purpose_contract(training, reserved, labels, *, parent):
    design = freeze(training, reserved, parent=parent, arm="described")
    if type(labels) is not tuple or len(labels) != len(training):
        raise ValueError("incomplete_purpose_labels")
    for row, annotation in zip(training, labels, strict=True):
        if (
            type(annotation) is not tuple
            or len(annotation) != 2
            or annotation[0] != row.frame.binding
            or annotation[1] not in TASKS
            or (annotation[1] in ("direct", "adopt")) != (row.goal in ("read", "write"))
            or (annotation[1] == "later") != (row.goal == "mentor")
        ):
            raise ValueError("invalid_purpose_label")
    if {label for _, label in labels} != set(TASKS):
        raise ValueError("missing_purpose_class")
    return sha(encoded(["home.plan.purpose.v1", design, TASKS, labels]))


def _view(contract, index, name):
    return sha(encoded([contract, index, name]))


def train_purpose(training, reserved, vectors, labels, *, parent, contract):
    """Use the first question to learn speech acts and the last to check immediacy."""
    if purpose_contract(training, reserved, labels, parent=parent) != contract:
        raise ValueError("changed_purpose_training")
    rows, _ = _matrices(tuple(e.frame for e in training), vectors)
    first, last = rows.chunk(2, dim=1)
    tasks = tuple(role for _, role in labels)
    timing = tuple("now" if name in ("direct", "adopt") else "wait" for name in tasks)
    return tuple(
        {
            name: ridge.fit(x, [int(y == name) for y in target], contract=_view(contract, index, name))
            for name in sorted(set(target))
        }
        for index, (x, target) in enumerate(((first, tasks), (last, timing)))
    )


def purposes(models, cases, vectors, *, contract):
    if (
        not _pin(contract)
        or type(models) is not tuple
        or len(models) != 2
        or not all(type(bank) is dict for bank in models)
        or set(models[0]) != set(TASKS)
        or set(models[1]) != {"now", "wait"}
        or type(cases) is not tuple
        or not 1 <= len(cases) <= ridge.MAX_ROWS // 2
    ):
        raise ValueError("invalid_purpose_models")
    rows, _ = _matrices(cases, vectors)
    winners = []
    for i, (bank, x) in enumerate(zip(models, rows.chunk(2, dim=1), strict=True)):
        scores = [head.margins(x, _view(contract, i, name)) for name, head in bank.items()]
        names = tuple(bank)
        winners.append(
            [
                names[vals.index(max(vals))] if vals.count(max(vals)) == 1 else None
                for vals in zip(*scores, strict=True)
            ]
        )
    return tuple(
        Purpose(f.binding, contract, task, timing) for f, task, timing in zip(cases, *winners, strict=True)
    )


def reviewed(room, text, prediction, purpose, *, contract, review_contract):
    """Keep the whole proposal or withhold it. A review cannot promote a non-action."""
    decision = resolve(room, text, prediction, contract=contract)
    if (
        type(purpose) is not Purpose
        or purpose.binding != prediction.binding
        or not _pin(review_contract)
        or purpose.contract != review_contract
        or review_contract == contract
        or purpose.task not in (*TASKS, None)
        or purpose.timing not in ("now", "wait", None)
    ):
        raise ValueError("unbound_purpose")
    if decision.route in ("write", "read") and (
        purpose.task not in ("direct", "adopt") or purpose.timing != "now"
    ):
        return home.Decision("stop")
    return decision
