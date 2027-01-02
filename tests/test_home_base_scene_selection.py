"""Local model and step-boundary checks. No model weights or site enrollment required."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from office_registered_cases import catalog


@pytest.fixture
def scene(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_scene_selection

    return home_base_scene_selection


def ballots(*indices):
    def score(rows):
        assert len(rows) == 4
        vectors = [
            [float(j == pick) for j in range(len(q["options"]))]
            for (_, q), pick in zip(rows, indices, strict=True)
        ]
        return vectors, 50

    return score


@pytest.mark.parametrize(
    "votes,route",
    [
        ((0, 0, 0, 1), "write"),
        ((0, 0, 0, 0), "stop"),
        ((0, 1, 0, 1), "stop"),
        ((0, 2, 0, 1), "stop"),
        ((0, 0, 2, 1), "stop"),
        ((1, 0, 0, 1), "stop"),
        ((1, 0, 1, 1), "mentor"),
        ((0, 0, 1, 1), "stop"),
    ],
)
def test_no_execution_from_partial_votes(scene, votes, route):
    seen = []

    def once(rows):
        assert not seen
        assert all(state["用户原话"] == "请运行午休" for state, q in rows)
        seen.append(rows)
        return ballots(*votes)(rows)

    result, ms, binding = scene._decide("请运行午休", ["午休", "迎客"], "午休", once)
    assert result.route == route and len(seen) == 1 and ms == 50 and len(binding) == 64
    assert result.steps == ((("午休", "run"),) if route == "write" else ())


@pytest.mark.parametrize("fault", ["changed", "tie", "nan", "missing", "unnormalized", "wrong_time", "extra"])
def test_scene_vote_integrity(scene, fault):
    def broken(rows):
        out, ms = ballots(0, 0, 0, 1)(rows)
        if fault == "changed":
            rows[0][0]["用户原话"] = "另一条输入"
        if fault == "nan":
            out[1][0] = float("nan")
        if fault == "tie":
            out[1] = [0.5, 0.5, 0]
        if fault == "missing":
            out.pop()
        if fault == "extra":
            out.append([1, 0])
        if fault == "unnormalized":
            out[0] = [0.1, 0.3]
        return out, -1 if fault == "wrong_time" else ms

    args = ("午休", ["午休", "迎客"], "午休", broken)
    if fault == "tie":
        assert scene._decide(*args)[0].route == "stop"
    else:
        with pytest.raises(ValueError):
            scene._decide(*args)


def test_scope_omission_and_no_second_look(scene):
    source = dict(catalog(), registered_scenes=["午休", "迎客"], registered_rooms=["办公室", "客厅"])

    def other(*args):
        raise AssertionError("must not retry using the parent")

    review = SimpleNamespace(alerts=lambda *args: ())
    propose = scene._planner(other, review, ballots(0, 0, 0, 1), "2" * 64)

    def check(text):
        plan, batches, scopes = propose(source, dict(source, text=text))
        assert batches == 1 and scopes == 0 and plan["executed"] is False
        return plan

    assert check("运行午休")["steps"] == [dict(device="午休", operation="run")]
    assert check("在客厅运行午休")["route"] == "stop"
    assert check("运行迎客")["route"] == "stop"
    review.alerts = lambda *args: ((0, 1),)
    assert check("打开风机再运行午休")["abstained"] == "possible_unregistered_target"
    with pytest.raises(ValueError, match="wrong_scene_package"):
        scene.start(SimpleNamespace(digest="a" * 64), "b" * 64)


@pytest.mark.parametrize("fault", ["different_name", "different_request", "too_many", "replay"])
def test_single_use_step_questions(scene, monkeypatch, fault):
    import office_registered_scoring as lab

    monkeypatch.setattr(lab.svc, "unpack", lambda packet, reply: reply)
    calls = []

    def questions(*args):
        calls.append(1)
        return {"mode": "advice"}

    monkeypatch.setattr(lab, "member_advice", questions)
    plan = dict(route="write", steps=[dict(device="午休", operation="run")], preserve=[])
    trial = lab.Round(lambda req: dict(plan=plan, scope_batches=0), None, None, ["午休"])
    req = dict(id="first", text="午休")
    trial.answer(req)
    valid = dict(id="first", steps=dict(scene=dict(name="午休"), steps=[{}]))
    if fault == "replay":
        trial.answer(valid)
        assert calls == [1]
    else:
        bad = dict(
            id="other" if fault == "different_request" else "first",
            steps=dict(
                scene=dict(name="迎客" if fault == "different_name" else "午休"),
                steps=[{}] * (16 if fault == "too_many" else 1),
            ),
        )
        with pytest.raises(ValueError):
            trial.answer(bad)
        assert not calls
    with pytest.raises(ValueError, match="unmatched_scene_ballot"):
        trial.answer(valid)
    with pytest.raises(ValueError, match="unexpected_synthetic_turn"):
        trial.answer(req)
