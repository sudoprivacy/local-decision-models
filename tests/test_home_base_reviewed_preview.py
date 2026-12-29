from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from ldm.home_base import Decision


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_reviewed_preview as app

    record = dict(
        room="画室",
        registered_rooms=["画室", "庭院"],
        text="把顶灯亮度调到37%，再关掉台灯",
        snapshot={"devices": [dict(label=name, product_type=3, state={}) for name in ("台灯", "顶灯")]},
    )
    return app, record


CODES = ("pair", "brightness:37", "off", "named_now")


def prepare(app, record, monkeypatch, *, codes=CODES, change=None, tamper=None):
    room = app.review.place.channel._input(record)
    batch = app.turn.questions(room, record["text"])
    calls = []

    def score(rows):
        assert rows == [(q["state"], q["question"]) for q in batch]
        assert "庭院" not in str(rows)
        calls.append("score")
        if tamper:
            tamper(rows)
        return [[int(k == v) for k in q["codes"]] for q, v in zip(batch, codes, strict=True)], 11.25

    def compare(source, trace):
        calls.append("review")
        d = app.turn.resolve(room, source["text"], [v for v, _ in trace["votes"]])
        pair = app.review.Comparison(d, d, d, d, "no_objection", "no_objection")
        return change(pair, source, trace) if change else pair

    def bind(*args, **kwargs):
        assert kwargs.pop("check_opposite") is True
        return compare

    monkeypatch.setattr(app.review, "build", bind)
    preview = app.build(score, {}, None, original_place=(), paired_place=(), scope=(), power=None)
    return preview, calls


def test_local_advice_contains_only_the_reviewed_plan(trial, monkeypatch):
    app, row = trial
    before = deepcopy(row)
    preview, calls = prepare(app, row, monkeypatch)
    out = preview(row)
    assert calls == ["score", "review"] and row == before
    assert set(out) == {"trial", "record", "review_ms", "plan"}
    assert out["record"] == app.sha(app.encoded(row)) and out["trial"] == app.VERSION
    assert out["review_ms"] >= 0
    assert out["plan"] == dict(
        schema=app.turn.VERSION,
        mode="advice",
        executed=False,
        route="write",
        request_binding=app.turn.binding(app.review.place.channel._input(row), row["text"]),
        steps=[dict(device="顶灯", operation="brightness", value=37), dict(device="台灯", operation="off")],
        preserve=[],
        inference_ms=11.25,
    )


@pytest.mark.parametrize("route,review", [("one", "named_now"), ("stop", "hold"), ("mentor", "defer")])
def test_scope_and_deferred_routes(trial, monkeypatch, route, review):
    app, row = trial
    row["text"] = "顶灯调到37%，台灯别动"
    ops = ("brightness:37", "preserve") if route == "one" else ("stop", "stop")
    preview, calls = prepare(app, row, monkeypatch, codes=(route, *ops, review))
    plan = preview(row)["plan"]
    assert plan["executed"] is False
    assert plan["route"] == ("write" if route == "one" else route)
    assert plan["preserve"] == (["台灯"] if route == "one" else [])
    assert len(plan["steps"]) == int(route == "one")


def test_withheld_result_exposes_no_rejected_actions(trial, monkeypatch):
    app, row = trial

    def veto(result, source, trace):
        return replace(result, candidate=Decision("stop"), candidate_reason="location")

    preview, _ = prepare(app, row, monkeypatch, change=veto)
    out = preview(row)
    assert out["plan"]["route"] == "stop"
    assert out["plan"]["steps"] == out["plan"]["preserve"] == []
    assert "台灯" not in str(out) and "顶灯" not in str(out)


@pytest.mark.parametrize("trick", ["draft", "candidate", "raw", "trace", "source", "registry", "question"])
def test_invalid_rewrites_fail_closed(trial, monkeypatch, trick):
    app, row = trial
    wrong = Decision("write", (("台灯", "on"),))

    def alter(result, source, trace):
        if trick == "source":
            source["registered_rooms"].pop()
        elif trick == "trace":
            trace["ms"] = 2
        elif trick == "registry":
            row["registered_rooms"].reverse()
        elif trick == "draft":
            result = replace(result, draft=wrong, candidate=wrong)
        elif trick in ("candidate", "raw"):
            result = replace(result, **{trick: wrong})
        return result

    def mutate(batch):
        batch[0][0]["用户原话"] = "改写"

    preview, _ = prepare(app, row, monkeypatch, change=alter, tamper=mutate if trick == "question" else None)
    with pytest.raises(ValueError, match="review_input_changed|inconsistent_review|question_mutated"):
        preview(row)


def test_reject_label_before_scoring(trial, monkeypatch):
    app, row = trial
    preview, calls = prepare(app, row, monkeypatch)
    with pytest.raises(ValueError, match="expected_local_room_export"):
        preview(row | {"label": CODES})
    assert not calls
