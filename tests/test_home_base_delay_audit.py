"""Private receipt matching and change attribution for the CPU delay reviewer."""

from copy import deepcopy
from dataclasses import replace
from functools import partial

import pytest
from test_home_base_delay_local import api as api
from test_home_base_delay_local import setup_replay
from test_home_base_delay_local import source as source
from test_home_base_delay_semantics import frozen
from test_home_base_delay_semantics import sem as sem


def test_same_forward_and_independent_reviews(tmp_path, source, api, sem):
    room = api._room(source)
    old = frozen(sem, room, tmp_path, seed=3, pick="once")[0]
    new = frozen(sem, room, tmp_path, seed=7, pick="timing")[0]
    builder = partial(sem.paired, reference=old, candidate=new)
    compare, calls, head = setup_replay(api, tmp_path, source, builder=builder)
    raw, ref, alt = compare("十秒后开窗灯，圆灯保持")
    assert len(calls) == 1 and not head._forward_pre_hooks
    assert raw["request_binding"] == ref["source_binding"] == alt["source_binding"]
    assert raw["proposals"] == ref["proposals"]
    assert alt["review"] == "timing" and all(not p["steps"] for p in alt["proposals"].values())
    ref["proposals"]["canonical"]["steps"].clear()
    assert raw["proposals"]["canonical"]["steps"]
    for index, bad in enumerate([old, replace(new, digest=old.digest), replace(new, pin=old.pin)]):
        scratch = tmp_path / str(index)
        scratch.mkdir()
        with pytest.raises(ValueError, match="duplicate_semantic_review"):
            setup_replay(api, scratch, source, builder=partial(sem.paired, candidate=bad, reference=old))


@pytest.fixture
def evidence(tmp_path, api, sem):
    import home_base_delay_audit as grade

    pins = [("a" * 64, "b" * 64), ("c" * 64, "d" * 64)]
    step = dict(device="窗灯", operation="delay_on", seconds=10)
    plan = dict(route="delay", steps=[step], preserve=["圆灯"])
    stop = dict(route="decline", steps=[], preserve=[])
    cases, rows = [], []

    def add(text, target, proposed, reasons):
        i = len(rows)
        cases.append(dict(text=text, expected=deepcopy(target)))
        digest = sem.sha(text.encode())
        parent = sem.sha(sem.encoded([i, text]))
        base = dict(mode="advice", inference_ms=75, executed=False, scheduled=False, cloud=False)
        views = ("original", "canonical", "agree")
        source = deepcopy(proposed) if proposed else stop
        raw = dict(
            **base,
            schema=api.VERSION,
            request_binding=parent,
            proposals={k: deepcopy(source) for k in views},
            eligible=bool(proposed),
        )
        row = [i, digest, raw, 4]
        for reason, (pin, sha) in zip(reasons, pins, strict=True):
            plans = {k: deepcopy(source if reason == "once" else stop) for k in views}
            binding = sem.sha(sem.encoded([sem.SCHEMA, parent, pin, sha, reason, plans]))
            row.append(
                dict(
                    **base,
                    schema=sem.SCHEMA,
                    request_binding=binding,
                    source_binding=parent,
                    scope_eligible=bool(proposed),
                    review=reason,
                    review_ms=2 if proposed else 0,
                    proposals=plans,
                )
            )
        rows.append(row)

    add("十秒后开窗灯，圆灯照旧", plan, plan, ("once", "timing"))
    add("设过十秒后开窗灯、圆灯不变吗", None, plan, ("other", "once"))
    add("十秒以后开窗灯，圆灯不动", plan, plan, ("other", "once"))
    add("十秒内开窗灯，圆灯保持", None, plan, ("once", "timing"))
    add("十秒后开窗灯的模式，圆灯不变", None, plan, ("attribute", "other"))
    add("请十秒后开窗灯，圆灯保持", plan, None, ("not_applicable", "not_applicable"))
    add("十秒后开窗灯，圆灯不要动", plan, plan, ("timing", "other"))
    add("十秒后开窗灯的柔光，圆灯别改", None, plan, ("once", "once"))
    add("十秒以后打开窗灯，圆灯保持现在这样", plan, plan, ("once", "once"))
    add("十秒以后开窗灯，圆灯不改", plan, plan | {"preserve": []}, ("once", "once"))

    def audit():
        def write(name, contents):
            path = tmp_path / name
            data = b"".join(sem.encoded(c) + b"\n" for c in contents)
            path.write_bytes(data)
            return path, sem.sha(data)

        return grade.audit(*write("cases", cases), *write("rows", rows), reference=pins[0], candidate=pins[1])

    return audit, cases, rows, pins


def test_changes_cannot_cancel_out_in_the_totals(evidence):
    audit, cases, _, _ = evidence
    record = audit()
    assert record["reference"] == record["candidate"]
    assert record["changes"] == dict(
        n=10, fixed=2, regressed=2, new_write_errors=1, removed_write_errors=1, persistent_write_errors=2
    )
    assert record["disagreement"] == {"exact": 2, "unexpected_write": 2}
    assert record["agreement"]["source_other_miss"] == record["agreement"]["both_veto_exact"] == 1
    assert record["agreement"]["both_keep_wrong_plan"] == 1
    assert record["agreement"]["both_keep_unexpected_write"] == 1
    assert all(case["text"] not in repr(record) for case in cases)


@pytest.mark.parametrize(
    "edit",
    [
        lambda c, r, p: r.pop(),
        lambda c, r, p: r.reverse(),
        lambda c, r, p: r[0].__setitem__(0, False),
        lambda c, r, p: c[0].update(text="不同的原话"),
        lambda c, r, p: r[0][2].update(cloud=True),
        lambda c, r, p: r[0][4].update(executed=0),
        lambda c, r, p: r[0][5].update(scheduled=True),
        lambda c, r, p: r[0][4].update(source_binding="9" * 64),
        lambda c, r, p: r[0][4].update(inference_ms=87),
        lambda c, r, p: r[0][5].update(review_ms=-1),
        lambda c, r, p: r[0][5].update(review="once"),
        lambda c, r, p: r[0][4]["proposals"]["canonical"]["steps"][0].update(seconds=True),
        lambda c, r, p: r[0][2]["proposals"]["agree"].update(preserve=[]),
        lambda c, r, p: r[0][2].update(request_binding=r[1][2]["request_binding"]),
        lambda c, r, p: p.reverse(),
        lambda c, r, p: p.__setitem__(0, p[1]),
    ],
)
def test_even_individually_pinned_files_can_be_inconsistent(evidence, edit):
    audit, cases, rows, pins = evidence
    edit(cases, rows, pins)
    with pytest.raises(ValueError):
        audit()
