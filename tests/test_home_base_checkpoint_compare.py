from copy import deepcopy
from pathlib import Path

import pytest

from ldm.home_base import Decision


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_checkpoint_compare as audit

    return audit


def sample(study, *codes, text="开窗边灯，木架灯维持原样"):
    record = dict(
        room="楼梯间",
        registered_rooms=["楼梯间"],
        text=text,
        snapshot={"devices": [dict(label=name, product_type=3, state={}) for name in ("窗边灯", "木架灯")]},
    )
    room = study.rc.place.channel._input(record)
    questions = study.turn.questions(room, text)
    ps = [[int(k == vote) for k in row["codes"]] for row, vote in zip(questions, codes, strict=True)]
    trace = study.rc.place.channel.score_batch(questions, lambda _: (ps, 12), turn_review=True)
    return record, trace


def replay(study):
    def review(row, trace):
        assert "labels" not in row
        d = study.turn.resolve(
            study.rc.place.channel._input(row), row["text"], [v for v, _ in trace["votes"]]
        )
        return study.rc.Comparison(d, d, d, d, "no_objection", "no_objection")

    return review


GOAL = Decision("write", (("窗边灯", "on"),), ("木架灯",))
MATCH = ("one", "on", "preserve", "named_now")
OTHER = ("one", "preserve", "off", "named_now")


def test_improvement_cannot_offset_a_new_error(study):
    trials = []
    for suffix in ("", "。"):
        row, good = sample(study, *MATCH, text="开窗边灯，木架灯维持原样" + suffix)
        _, wrong = sample(study, *OTHER, text=row["text"])
        trials.append((row, GOAL, good, wrong) if suffix else (row, GOAL, wrong, good))
    original = deepcopy(trials)
    report = study.audit(trials, replay(study))
    assert trials == original and "木架" not in str(report)
    for counts in report["stages"].values():
        assert counts["before_correct"] == counts["after_correct"] == 1
        assert counts["new_write_errors"] == counts["removed_write_errors"] == 1
        assert counts["after_changed_protected"] == counts["lost_correct_writes"] == 1
    d = report["diagnostics"]["before"]
    assert d["multiple"] == d["miss_first"] == d["miss_second"] == 1
    assert d["retained"] == d["wrong_write"] == 1


def test_isolate_scope_and_review_failures(study):
    row, good = sample(study, *MATCH)
    _, scope = sample(study, "pair", *MATCH[1:])

    def hold(row, trace):
        d = replay(study)(row, trace).raw
        return study.rc.Comparison(d, d, d, study.rc.STOP, "no_objection", "location")

    out = study.audit([(row, GOAL, scope, good)], hold)
    assert out["diagnostics"]["before"]["only_scope"] == 1
    assert out["diagnostics"]["after"]["lost_location"] == 1
    assert out["stages"]["raw"]["fixed"] == 1 and out["stages"]["candidate"]["fixed"] == 0


def test_no_write_controls_are_never_credited_as_actions(study):
    row, good = sample(study, *MATCH)
    _, idle = sample(study, "stop", "stop", "stop", "hold")
    result = study.audit([(row, None, idle, good)], replay(study))
    counts = result["stages"]["raw"]
    assert counts["before_correct"] == counts["after_wrong_writes"] == 1
    assert counts["before_correct_writes"] == counts["after_correct_writes"] == 0
    assert not result["diagnostics"]["after"]


def test_recovery_must_reuse_an_original_endpoint(study):
    record, trace = sample(study, "pair", "on", "preserve", "named_now")
    pair = (record, GOAL, trace, trace)

    def recover(row, scores):
        return study.rc.Comparison(study.rc.STOP, draft, draft, draft, "no_objection", "no_objection")

    draft = GOAL
    result = study.audit([pair], recover)
    assert result["diagnostics"]["after"]["retained_recovery"] == 1
    result = study.audit([(record, None, trace, trace)], recover)
    assert result["diagnostics"]["after"]["retained_wrong_recovery"] == 1
    draft = Decision("write", (("窗边灯", "off"),), ("木架灯",))
    with pytest.raises(ValueError, match="inconsistent_checkpoint_review"):
        study.audit([pair], recover)


def test_checkpoints_require_aligned_frozen_requests(study):
    row, good = sample(study, *MATCH)
    _, other = sample(study, *MATCH, text=row["text"] + "。")
    pair = (row, GOAL, good, good)
    for rows, msg in [
        ([], "empty_checkpoint"),
        ([pair] * 2, "duplicate_checkpoint"),
        ([(row, GOAL, good, other)], "response_mismatch"),
    ]:
        with pytest.raises(ValueError, match=msg):
            study.audit(rows, replay(study))

    def replace(*args):
        d = study.rc.STOP
        return study.rc.Comparison(d, d, d, d, "upstream", "upstream")

    with pytest.raises(ValueError, match="inconsistent_checkpoint_review"):
        study.audit([pair], replace)
