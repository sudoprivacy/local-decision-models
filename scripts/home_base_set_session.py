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


def _mixed_alias(source, record):
    # A registered label can hide a member or create a new numbered series.
    # Never collapse a series reconstructed from two different naming views.
    if record["snapshot"] == source["snapshot"]:
        return False
    raw = dict(source, text=record["text"])
    for doc in (raw, record):
        room = sets.audit.coverage._input(doc)
        prefixes = tuple(sets._candidates(room))
        words = tuple(sets.h.Device(f.alias, "lamp") for f in prefixes)
        if any(d in words for _, _, d in sets.h._reference_spans(room.devices + words, record["text"])):
            return True
    return False


def build(factory, score):
    """Share one model. Bind each group result to the enriched inputs and all checks."""
    from home_base_room_cli import _checked

    normal = factory(score)

    def advise(source, record):
        if _mixed_alias(source, record):
            binding = sha(encoded([VERSION, source, record, "mixed_names"]))
            return _plan(sets.h.Decision("stop"), binding, 0, "mixed_group_names"), 0, 0

        results, actual, scope_ms = [], [], []

        def submit(logical):
            family, expected = sets.project(record)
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
            vectors, ms = score(batch)
            if raw != encoded(batch):
                raise ValueError("mutated_scope_question")
            scope_ms.append(ms)
            return vectors, ms

        group = sets.review(record, submit, scope)
        if group is None:
            if results or scope_ms:
                raise ValueError("unexpected_group_result")
            result = normal(deepcopy(record))
            return _checked(record, result)["plan"], 1 + int(result.timing is not None), 0
        ms = sum(scope_ms) + sum(r.receipt["plan"]["inference_ms"] for r in results)
        binding = sha(encoded([VERSION, source, group.binding]))
        return _plan(group.decision, binding, ms, group.reason), len(actual), len(scope_ms)

    return advise


def load(model, root, pin):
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

    return build(factory, score)
