"""Offline study of which named light survives a correction and in which state.

Score the original words once. Put the room-name facts on the two whole-turn
questions only. The direction check can withhold a proposed change, never
supply an action or turn a rejection into a request to operate a device.
"""

from copy import deepcopy
from dataclasses import replace

import home_base_direction_preview as direction
import home_base_named_room as named
import home_base_release_audit as audit
import home_base_role_numbers as numbers
import home_base_room_cli as cli
import home_base_values as values
import torch
from home_base_prepare import encoded, sha
from safetensors.torch import load

from ldm import home_base as home

VERSION = "home.offline.pair-review.v1"


def _restore(parent, raw, pin):
    """Use the exact vocabulary and architecture of the sealed room kit."""
    if type(raw) is not bytes or sha(raw) != pin or parent.training:
        raise ValueError("invalid_pair_reviewer")
    state = load(raw)
    if any(
        key not in parent.state_dict()
        or tensor.dtype != parent.state_dict()[key].dtype
        or not torch.isfinite(tensor).all().item()
        for key, tensor in state.items()
    ):
        raise ValueError("invalid_pair_parameters")
    model = deepcopy(parent)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def _context(batch, room, text):
    rows = deepcopy(batch)
    refs = home._reference_spans(room.devices, text)
    targets = {d.name: home.KINDS["lamp"] for _, _, d in refs}
    if len(rows) != 4 or len(targets) != 2:
        raise ValueError("unexpected_pair_layout")
    for i, (state, _) in enumerate(rows):
        if (
            state["用户原话"] != text
            or state["房间"] != room.name
            or state["点名对象"] != targets
            or list(state["点名对象"]) != list(targets)
            or "本房间已登记的完整设备名" in state
            or "地点核对" in state
        ):
            raise ValueError("different_pair_question")
        if i in (0, 3):
            state["本房间已登记的完整设备名"] = list(targets)
            state["地点核对"] = "登记名称内部的字属于名字。若用户另外指定了别的地点，不操作本房间。"
    return rows


def _role(model, row):
    return numbers.roles.choice(numbers.predict(model, [row])[0])


def _choose(options, scope, room, text, trace):
    """Select reviewers before the full review, without modifying shared state."""
    votes, draft = audit.checked_power_draft(room, text, trace, final_state=True)
    if (
        (votes[0], votes[-1]) != ("one", "named_now")
        or draft.route != "write"
        or len(draft.steps) != 1
        or len(draft.preserve) != 1
    ):
        return options
    device, op = draft.steps[0]
    names = direction.effects.power._targets(room, text)
    mask = names.index(device) + 1
    if (
        op not in ("on", "off")
        or votes[mask] != op
        or votes[3 - mask] != "preserve"
        or draft.preserve != (names[2 - mask],)
    ):
        return options
    models = options["models"]
    row = numbers.encode(room, text)
    prior = models["heads"]["scope"]
    if _role(prior, row) != 3 - mask or _role(scope, row) != mask:
        return options
    _, left, right = models["scope"]
    if left is right or any(_role(m, row) != mask for m in (left, right)):
        return options
    effect = direction.effects.encode(room, text)
    if direction.compare(room, text, draft, numbers.predict(models["power"], [effect])[0]) != "agree":
        return options
    return dict(options, models=dict(models, heads=dict(models["heads"], scope=scope)))


def _veto(plan, room, text, revision, effects):
    """Inspect the final proposal, including a survivor recovered from a stopped draft."""
    if plan["route"] != "write" or len(plan["steps"]) != 1 or len(plan["preserve"]) != 1:
        return False
    item = plan["steps"][0]
    if item["operation"] not in ("on", "off"):
        return False
    proposal = home.Decision("write", ((item["device"], item["operation"]),), tuple(plan["preserve"]))
    row = direction.effects.encode(room, text)
    mask = direction.effects.power._targets(room, text).index(item["device"]) + 1
    if _role(revision, row) != mask:
        return False
    return direction.compare(room, text, proposal, numbers.predict(effects, [row])[0]) != "agree"


def experiment(parent, select, opts, edits, purpose, guard, address, *, scope, effects):
    """Return a separate, advice-only identity and individual factory for an offline replay."""
    models = opts["models"]
    reviewer = _restore(models["heads"]["scope"], *scope)
    verifier = _restore(models["power"], *effects)
    direction.check_model(verifier)
    pin = sha(encoded([VERSION, parent, scope[1], effects[1]]))
    original = named._individual(parent, select, opts, edits, purpose, guard, address)

    def factory(score):
        normal = original(score)

        def review(record):
            room = named.update.kit.amounts._input(record)
            text = record["text"]
            refs = home._reference_spans(room.devices, text)
            if (
                len(refs) != 2
                or refs[0][2] == refs[1][2]
                or any(d.kind != "lamp" for _, _, d in refs)
                or named.update.kit.amounts.amounts(room, text)
            ):
                return normal(record)
            first = []

            def enrich(batch):
                if first:
                    return score(batch)
                rows = _context(batch, room, text)
                first.append(sha(encoded(rows)))
                answer = score(rows)
                if sha(encoded(rows)) != first[0]:
                    raise ValueError("mutated_pair_question")
                return answer

            def choose(doc, trace):
                options, arms = select(doc, trace)
                improved = _choose(options, reviewer, room, text, trace)
                return improved, (*arms, improved is not options)

            result = named.update._factory(pin, choose, opts, edits, purpose, guard)(enrich)(record)
            receipt = cli._checked(record, result)
            plan = receipt["plan"]
            if values._sources(room, text) == [] and _veto(
                plan, room, text, models["heads"]["revision"], verifier
            ):
                plan = dict(
                    plan, route="stop", steps=[], preserve=[], abstained="unconfirmed_revision_direction"
                )
                receipt = dict(receipt, plan=plan, explicit_preserve=[], withdrawn=[])
            binding = sha(encoded([pin, first[0], result.binding, receipt]))
            reviewed = replace(result, receipt=receipt, binding=binding)
            cli._checked(record, reviewed)
            return reviewed

        return review

    return pin, factory
