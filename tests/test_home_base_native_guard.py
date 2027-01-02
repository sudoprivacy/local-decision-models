"""Test the offline, veto-only native-language check in the employee wire path."""

from copy import deepcopy
from datetime import UTC, datetime, timedelta

import home_base_native_guard as guard
import pytest
from test_home_base_mixed_provider import make_case, pipe

from ldm.mentor import native_power


@pytest.fixture()
def candidate(tmp_path, monkeypatch):
    text = "打开射灯，把筒灯关上"
    request, original, plan, calls, path, packet = make_case(tmp_path, monkeypatch, text)
    request["mixed_plan"]["contract"] = guard.provider.LIGHTING_SOURCE
    plan["steps"][1] = dict(device="射灯", operation="on")
    doc = guard.provider.service.catalog(path, request["mixed_plan"]["catalog"])
    room = guard.from_snapshot(
        doc["room"], doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ()))
    )
    order, group = guard.turn.questions(room, text)
    assert order == ("射灯", "筒灯")
    row = dict(version=guard.turn.VERSION, binding=guard.turn.letter.binding(group), choices=["A", "A", "B"])
    return request, original, plan, room, row, path, packet


@pytest.mark.parametrize(
    "codes,keep",
    [
        ("AAB", True),
        ("BAB", False),
        ("CAB", False),
        ("DAB", False),
        ("EAB", False),
        ("ABA", False),
        ("AAC", False),
        ("AAD", False),
        ("AAE", False),
        (["A", None, "B"], False),
    ],
)
def test_unchanged_wire_or_declined_plan(candidate, codes, keep):
    data, original, plan, room, row, *_ = candidate
    copy = deepcopy(data)
    calls = []

    def blind(text):
        calls.append(text)
        return dict(row, choices=list(codes))

    answer = pipe(data, guard.review_power(room, original, blind))
    assert data == copy and calls == [data["text"]]
    assert answer["binding"] == native_power._binding(data) and not answer["executed"]
    assert answer["request_id"] == data["request_id"]
    evidence = answer["evidence"]
    if keep:
        assert evidence["steps"] == plan["steps"] and evidence["preserve"] == []
    else:
        assert evidence == dict(source=guard.provider.LIGHTING_SOURCE, reason="ineligible")


def test_cannot_resurrect_stop_or_override_another_family(tmp_path, monkeypatch):
    data, original, plan, _, path, _ = make_case(tmp_path, monkeypatch)
    data["mixed_plan"]["contract"] = guard.provider.LIGHTING_SOURCE
    doc = guard.provider.service.catalog(path, data["mixed_plan"]["catalog"])
    room = guard.from_snapshot(doc["room"], doc["snapshot"])

    def never(text):
        raise AssertionError("unrelated native opinion")

    wrapped = guard.review_power(room, original, never)
    assert plan["steps"][1]["operation"] == "brightness"
    assert pipe(data, wrapped)["evidence"]["steps"] == plan["steps"]
    plan.update(route="stop", steps=[])
    assert pipe(data, wrapped)["evidence"]["reason"] == "ineligible"


def test_kept_and_retracted_have_different_bindings(candidate):
    data, _, _, room, row, *_ = candidate
    expected = (("射灯", "on"), ("筒灯", "preserve"))
    assert guard.agrees(room, data["text"], dict(row, choices=list("AAC")), expected)
    assert not guard.agrees(room, data["text"], dict(row, choices=list("AAD")), expected)


def test_wrong_question_stale_or_mutated_request_fail_closed(candidate, monkeypatch):
    raw, original, _, room, row, *_ = candidate
    with pytest.raises(ValueError, match="receipt"):
        guard.review_power(room, original, lambda text: dict(row, binding="c" * 64))(raw)

    class Future(datetime):
        @classmethod
        def now(cls, tz=UTC):
            return datetime.now(tz) + timedelta(seconds=10)

    def delayed(_):
        monkeypatch.setattr(guard, "datetime", Future)
        return row

    with pytest.raises(ValueError, match="stale"):
        guard.review_power(room, original, delayed)(raw)

    def replace(_):
        raw["request_id"] = "f" * 32
        return row

    with pytest.raises(ValueError, match="changed"):
        guard.review_power(room, original, replace)(raw)


def test_reject_unrelated_evidence(candidate):
    raw, original, _, room, row, *_ = candidate

    def mutate(data):
        return dict(original(data), executed=True)

    with pytest.raises(ValueError, match="unbound"):
        guard.review_power(room, mutate, lambda _: row)(raw)


def test_full_reviewer_keeps_original_binding(candidate):
    data, _, plan, room, row, path, q = candidate

    def ask(text):
        assert text == data["text"]
        return q, dict(
            schema=q["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=75,
            batches=1,
            scope_batches=0,
            binding=guard.provider.service.wire.digest([q, plan, 75, 1, 0]),
        )

    review = guard.reviewer(
        source=path,
        kit_pin=data["mixed_plan"]["kit"],
        catalog_pin=data["mixed_plan"]["catalog"],
        ask=ask,
        assess=lambda _: row,
    )
    assert pipe(data, review)["evidence"]["steps"] == plan["steps"]
