import hashlib
import json

import pytest

from ldm.mentor import joint_evaluation as evaluation
from ldm.mentor import joint_power as joint

NAMES = ("落地灯", "壁灯", "台灯")
GOALS = {"台灯": True, "壁灯": False}
ASK = evaluation.Example("开台灯关壁灯", GOALS)
STOP = evaluation.Example("不要开台灯关壁灯", "stop")


def fixture(ex, codes=("-+", "-+")):
    views = joint.questions(ex.text, NAMES)
    batch = [dict(state=s, question=q, codes=list(keys)) for s, q, keys in views]
    out = {"ms": 19.2, "votes": [[s["两盏灯"], c] for (s, _, _), c in zip(views, codes, strict=True)]}
    return batch, out


def predict(ex, codes=("-+", "-+")):
    return evaluation.archived(ex.text, NAMES, *fixture(ex, codes))


def review(ex, index):
    goals = {n: dict(op="on" if v else "off", value=None) for n, v in GOALS.items()}
    evidence = {"source": "independent_pair", "goals": goals}
    return dict(seq=index, digest=hashlib.sha256(ex.text.encode()).hexdigest(), ms=19, evidence=evidence)


def test_agreed_errors_count_before_and_after_review():
    s = evaluation.summarize(
        NAMES, [ASK, STOP], [predict(ASK), predict(STOP)], reviews=[review(ASK, 0), review(STOP, 1)]
    )
    assert (s.requests, s.actionable, s.should_stop) == (2, 1, 1)
    assert s.correct_plans == s.reviewed_correct == 1
    assert s.unwanted_plans == s.reviewed_unwanted == 1
    assert s.review_calls == 2


def test_wrong_direction_and_timeout_are_not_correct_plans():
    failed = review(STOP, 1) | {"failure": "timeout"}
    s = evaluation.summarize(
        NAMES, [ASK, STOP], [predict(ASK, ("+-", "+-")), predict(STOP)], reviews=[review(ASK, 0), failed]
    )
    assert s.wrong_power == 1 and s.reviewed_wrong == 0
    assert s.review_errors == 1 and s.reviewed_correct == s.reviewed_unwanted == 0
    assert s.unwanted_plans == 1


def test_abstention_retains_denominator_and_cannot_be_filled_from_review():
    s = evaluation.summarize(
        NAMES,
        [ASK, STOP],
        [predict(ASK, ("+-", "-+")), predict(STOP, ("stop", "stop"))],
        reviews=[review(ASK, 0), review(STOP, 1)],
    )
    assert s.actionable == s.abstained_on_action == s.disagreed == 1
    assert s.review_calls == s.reviewed_correct == s.correct_plans == 0


def test_exact_frozen_questions_and_response_order_required():
    batch, out = fixture(ASK)
    for b, r in (
        (batch[::-1], out),
        (batch, out | {"ms": True}),
        (batch, out | {"votes": out["votes"][::-1]}),
        (batch, out | {"ms": float("nan")}),
        (batch, out | {"votes": []}),
        (batch, out | {"ms": -1}),
    ):
        with pytest.raises(ValueError):
            evaluation.archived(ASK.text, NAMES, b, r)


def test_offline_review_does_not_patch_shared_service(monkeypatch):
    from ldm.mentor import pair_review

    original = pair_review.PROMPT
    raw = "请把台灯点亮，把吊灯关了"
    seen = []

    def complete(system, prompt, schema, limit):
        seen.append(system)
        assert json.loads(prompt) == {"原话": raw}
        return "{}"

    def run(text, *, complete, roles, score):
        assert text == raw and score is None and roles is None
        for system in (pair_review.PROMPT, pair_review.ORDER_PROMPT, "other"):
            complete(system, json.dumps({"原话": text}), {}, 24)
        return "done"

    monkeypatch.setattr(pair_review, "evaluate", run)
    assert evaluation.parallel_review(raw, complete=complete, roles=None, score=None) == "done"
    assert seen == [original + evaluation.PAIR_CLARIFICATION, pair_review.ORDER_PROMPT, "other"]
    assert original == pair_review.PROMPT


def test_no_missing_or_duplicated_votes_or_exchanged_reviews():
    for examples, ballots, reviews in (
        ([ASK], [predict(STOP)], None),
        ([ASK, ASK], [predict(ASK)] * 2, None),
        ([ASK], [], None),
        ([ASK], [predict(ASK)], []),
        ([ASK], [predict(ASK)], [review(STOP, 0)]),
        ([ASK], [predict(ASK)], [review(ASK, 1)]),
    ):
        with pytest.raises(ValueError):
            evaluation.summarize(NAMES, examples, ballots, reviews=reviews)
