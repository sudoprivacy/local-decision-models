"""Experimental numbered lamp plans for a local, non-executing room session.

The authenticated inventory supplies candidate members, never a gateway group
or a grant. Only the model decides the requested roles and actions.
"""

from copy import deepcopy
from dataclasses import replace

import home_base_lamp_sets as sets
from home_base_prepare import encoded, sha

from ldm.home_base_yeelight import _step

VERSION = "home.room.numbered-sets.v1"


def context(batch, family):
    """Attach a membership fact, preserving the exact words and all options."""
    rows = deepcopy(batch)
    for state, _ in rows:
        if family.alias in state.get("点名对象", {}):
            state["点名对象"][family.alias] = "灯组"
            state["组内登记名称"] = list(family.members)
            state["范围说明"] = "这个灯组算一个点名对象，全部成员一起调整也只算一项；其他灯不属于这组。"
    return rows


def _plan(decision, binding, ms, reason):
    result = dict(
        schema=sets.audit.coverage.turn.VERSION,
        mode="advice",
        executed=False,
        request_binding=binding,
        inference_ms=ms,
        route=decision.route,
        steps=[_step(*step) for step in decision.steps],
        preserve=list(decision.preserve),
    )
    if reason:
        result["abstained"] = reason
    return result


def _mixed_alias(source, record, *, shared_endings=False):
    # A registered label can hide a member or create a new numbered series.
    # Never collapse a series reconstructed from two different naming views.
    if record["snapshot"] == source["snapshot"]:
        return False
    raw = dict(source, text=record["text"])
    for doc in (raw, record):
        room = sets.audit.coverage._input(doc)
        candidates = sets._candidates(room, shared_endings=shared_endings)
        words = tuple(sets.h.Device(f.alias, "lamp") for f in candidates)
        if any(d in words for _, _, d in sets.h._reference_spans(room.devices + words, record["text"])):
            return True
    return False


def room_questions(batch):
    """Clarify existing choices by capability, retaining all positions and the original request."""
    from ldm import home_base as home

    rows = deepcopy(batch)
    if len(rows) != 3:
        return rows
    state, route = rows[0]
    named = state.get("点名对象", {})
    if len(named) != 1:
        return rows
    name, kind = next(iter(named.items()))
    if kind == "灯组" and "组内登记名称" in state:
        if route["options"][:2] != [home._ROUTES["one"], home._ROUTES["pair"]]:
            raise ValueError("room_option_layout")
        route["options"][0] = "现在只要求调节这个灯组的全部成员。整组算一个对象，包括两条或多条一起开关。"
        route["options"][1] = "现在同时改变两个不同的点名对象，整组灯和组外另一件设备各算一个。"
    elif kind == home.KINDS["scene"]:
        role = rows[1][1]
        choices = home._choices(home.Device(name, "scene"), "")
        if list(choices) != ["run", "preserve", "stop"] or role["options"] != list(choices.values()):
            raise ValueError("room_option_layout")
        role["options"] = [
            "直接请求运行登记的场景。只说场景名称也可以是指令。",
            "场景保持原样，这次只改别的设备。",
            "不执行，包含讨论、举例、取消、条件、定时及其他不明确的请求。",
        ]
    elif kind == home.KINDS["sensor"]:
        if route["options"][2:3] != [home._ROUTES["read"]]:
            raise ValueError("room_option_layout")
        route["options"][2] = "询问这个传感器的读数、状态，或有没有检测到移动。口语提问也属于查询。"
    return rows


def _preview(factory, score, individual_factory=None):
    from home_base_room_service import OPTIONS_VERSION

    def advise(source, record):
        digests = []

        def scored(rows):
            raw = encoded(rows)
            answer = score(rows)
            if raw != encoded(rows):
                raise ValueError("mutated_room_question")
            digests.append(sha(raw))
            return answer

        def planning(batch):
            return scored(room_questions(batch))

        # Complement checks also have three rows. Their two-way choices
        # never use the planner's route menu, but must still be bound.
        plan, batches, scopes = _planner(factory, planning, scored, individual_factory, shared_endings=True)(
            source, record
        )
        if len(digests) != batches + scopes:
            raise ValueError("unbound_room_questions")
        binding = sha(encoded([OPTIONS_VERSION, plan["request_binding"], digests]))
        return dict(plan, request_binding=binding), batches, scopes

    return advise


def build(factory, score, *, room_options=False, individual_factory=None):
    """Share one model. Bind each group result to the enriched inputs and all checks."""
    if room_options:
        return _preview(factory, score, individual_factory)
    return _planner(factory, score, score, individual_factory, shared_endings=False)


def _planner(factory, score, scope_score, individual_factory, *, shared_endings):
    from home_base_room_cli import _checked

    # A logical group projected as a lamp must still use the original group checks.
    normal = (factory if individual_factory is None else individual_factory)(score)

    def advise(source, record):
        if _mixed_alias(source, record, shared_endings=shared_endings):
            binding = sha(encoded([VERSION, source, record, "mixed_names"]))
            return _plan(sets.h.Decision("stop"), binding, 0, "mixed_group_names"), 0, 0

        results, actual, scope_ms = [], [], []

        def submit(logical):
            family, expected = sets.project(record, shared_endings=shared_endings)
            if results or logical != expected:
                raise ValueError("different_group_view")

            def enriched(batch):
                rows = context(batch, family)
                raw = encoded(rows)
                answer = score(rows)
                if raw != encoded(rows):
                    raise ValueError("mutated_group_question")
                actual.append(sha(raw))
                return answer

            result = factory(enriched)(deepcopy(logical))
            _checked(logical, result)
            if len(actual) != 1 + int(result.timing is not None):
                raise ValueError("unbound_group_inputs")
            bound = sha(encoded([VERSION, result.binding, actual]))
            results.append(result)
            return replace(result, binding=bound)

        def scope(batch):
            if not results or scope_ms:
                raise ValueError("unexpected_scope_review")
            raw = encoded(batch)
            vectors, ms = scope_score(batch)
            if raw != encoded(batch):
                raise ValueError("mutated_scope_question")
            scope_ms.append(ms)
            return vectors, ms

        group = sets.review(record, submit, scope, shared_endings=shared_endings)
        if group is None:
            if results or scope_ms:
                raise ValueError("unexpected_group_result")
            result = normal(deepcopy(record))
            return _checked(record, result)["plan"], 1 + int(result.timing is not None), 0
        ms = sum(scope_ms) + sum(r.receipt["plan"]["inference_ms"] for r in results)
        binding = sha(encoded([VERSION, source, group.binding]))
        return _plan(group.decision, binding, ms, group.reason), len(actual), len(scope_ms)

    return advise


def load(model, root, pin, *, room_options=False):
    """Use the same artifact checks as the default room service and one 9B."""
    import os

    import home_base_room_kit as kit

    _, training, opts, edits, purpose, guard = kit._checked(model, root, pin)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    score = kit.amounts.kit.edits.core.contact.base.replay.runtime(
        model, root / "request" / "planner" / "core" / "adapter", training
    )

    def factory(call):
        return kit._reviewer(pin, call, opts, edits, purpose, guard)

    return build(factory, score, room_options=room_options)
