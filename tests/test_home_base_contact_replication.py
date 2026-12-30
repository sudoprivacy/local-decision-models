"""Check that the compact comparison cannot be used as a normal request receipt."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contact_replication as rep

    x = dict(
        text="断开右继电器的第1路",
        room="合成间",
        registered_rooms=["合成间"],
        snapshot=dict(
            devices=[
                dict(label="右继电器", product_type=7, state={"channel_power": {"1": False, "2": False}})
            ]
        ),
    )
    room = rep.audit.preview._input(x)
    t = x["text"]
    q = rep.questions(room, t)
    original = rep.alias.turn.questions(room, t)
    assert q[0] == original[0] and q[2] == original[2]
    assert q[1]["question"] == original[1]["question"]
    assert q[1]["state"]["用户原话"] == "断开继电器甲的第1路"
    choices = ["one", "open:1", "named_now"]
    scores = [[float(c == v) for c in item["codes"]] for item, v in zip(q, choices, strict=True)]
    trace = rep.score_batch(q, lambda _: (scores, 11), turn_review=True)
    receipt = dict(
        trial=rep.audit.coverage.PREVIEW_VERSION,
        record=rep.sha(rep.encoded(x)),
        plan=dict(
            schema=rep.alias.turn.VERSION,
            mode="advice",
            executed=False,
            route="write",
            request_binding=rep.alias.turn.binding(room, t),
            preserve=[],
            steps=[dict(device="右继电器", operation="open", channel=1)],
        ),
        explicit_preserve=[],
        withdrawn=[],
    )
    return rep, x, trace, receipt, [(r["state"], r["question"]) for r in original]


@pytest.mark.parametrize("stop", [False, True])
def test_release_is_diagnostic_only(experiment, stop):
    rep, x, trace, receipt, questions = experiment
    previous = deepcopy(trace)

    def build(reuse):
        def invoke(_):
            vectors, ms = reuse(questions)
            assert vectors == [p for _, p in trace["votes"]] and ms == 11
            vectors[1].clear()
            if stop:
                receipt["plan"].update(route="stop", steps=[])
            return receipt

        return invoke

    result = rep.replay(x, trace, build)
    assert result.record == rep.sha(rep.encoded(x))
    assert result.scores == rep.sha(rep.encoded(previous))
    assert previous == trace
    assert result.raw.steps == (("右继电器", "open:1"),)
    assert result.reviewed.route == ("stop" if stop else "write")
    assert not hasattr(result, "plan")


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_origin",
        "no_score",
        "second_score",
        "wrong_question",
        "wrong_operation",
        "changed_request",
        "bad_vote",
        "missing_row",
    ],
)
def test_invalid_comparison_rejected(experiment, fault):
    rep, x, trace, receipt, questions = experiment
    if fault == "wrong_origin":
        x["text"] += "吧"
    if fault == "bad_vote":
        trace["votes"][1][0] = "close:1"
    if fault == "missing_row":
        trace["votes"].pop()

    def build(reuse):
        def invoke(r):
            if fault == "changed_request":
                r["text"] = "别动"
            if fault == "wrong_operation":
                receipt["plan"]["steps"][0]["operation"] = "close"
            if fault == "wrong_question":
                questions.reverse()
            if fault != "no_score":
                reuse(questions)
            if fault == "second_score":
                reuse(questions)
            return receipt

        return invoke

    with pytest.raises(ValueError):
        rep.replay(x, trace, build)
