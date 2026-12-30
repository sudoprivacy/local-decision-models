"""Fixed synthetic turns, local score arrays and loopback only."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_home_base_release_audit import trio, votes
from test_home_base_withdrawal_review import head


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_goal_replay

    return home_base_goal_replay


def _scored(m, label, trace):
    q = m.questions(label["record"], final_state=True)
    return m.score_batch(q, lambda _: ([v for _, v in trace["votes"]], trace["ms"]), turn_review=True)


@pytest.mark.parametrize("candidate", [True, False])
def test_rehearsal_pins_each_arm_before_connecting(replay, candidate, monkeypatch):
    import home_base_lamp_rehearsal as sim

    m = replay.audit
    labels, old, new = trio(m)
    a, b = votes(m, labels)
    pair = b if candidate else a
    pair[:] = [_scored(replay, row, v) for row, v in zip(labels, pair, strict=True)]
    args = (labels, old, new, a, b)
    flags = {"candidate_final_state": candidate, "reference_final_state": not candidate}
    stats = sim.power_matrix(*args, **flags)
    assert stats["physical_commands_sent"] == 0
    assert stats["splits"]["new_rooms"]["after"]["all_states_reached"] == 3
    monkeypatch.setattr(sim, "_LampFixture", lambda _: pytest.fail("opened before score validation"))
    with pytest.raises(ValueError, match="mismatched_score_receipt"):
        sim.power_matrix(*args)
    with pytest.raises(ValueError, match="invalid_power_arm"):
        m.power_stages(*args, reference_final_state=0)


def test_both_scores_required_for_prompt_comparison(replay, tmp_path):
    m = replay.audit
    paths = []
    pins = []
    for i, rows in enumerate(trio(m)):
        path = tmp_path / str(i)
        raw = b"".join(replay.encoded(row) + b"\n" for row in rows)
        path.write_bytes(raw)
        paths.append(path)
        pins.append(m.sha(raw))
    with pytest.raises(ValueError, match="both_score_files_required"):
        m.compare(*paths, *pins, candidate_final_state=True)


@pytest.mark.parametrize("text", ["请打开青灯", "查一下屋里的灯", "把青灯调到七成"])
def test_other_requests_unchanged(replay, text):
    row = trio(replay.audit)[0][0]["record"]
    row["text"] = text
    assert replay.questions(row, final_state=True) == replay.questions(row, final_state=False)


def test_spoken_goal_uses_actual_words_and_same_value_codes(replay):
    row = trio(replay.audit)[0][0]["record"]
    row["text"] = "把青灯亮度调到七成，灰灯关上"
    a, b = [replay.questions(row, final_state=f) for f in (False, True)]
    assert a != b and b[0] == a[0] and b[-1] == a[-1]
    assert "brightness:70" in b[1]["codes"]
    assert all(x["codes"] == y["codes"] and x["state"] == y["state"] for x, y in zip(a, b, strict=True))
    assert all(x["state"]["用户原话"] == row["text"] for x in b)


def _mock(replay, monkeypatch, record, receipt, *, calls=1):
    def build(score, *args):
        def run(source):
            assert record == source
            q = replay.questions(source, final_state=False)
            for _ in range(calls):
                score([(row["state"], row["question"]) for row in q])
            return deepcopy(receipt)

        return run

    monkeypatch.setattr(replay.preview, "build", build)
    return dict(
        options=None,
        edits=None,
        purpose=None,
        effects=lambda r, p: SimpleNamespace(binding="fixture", receipt=deepcopy(p)),
    )


def test_review_binds_the_actual_variant_even_if_the_answers_match(replay, monkeypatch):
    labels, _, new = trio(replay.audit)
    _, b = votes(replay.audit, labels)
    r = labels[1]["record"]
    changed = _scored(replay, labels[1], b[1])
    opts = _mock(replay, monkeypatch, r, new[1])
    left = replay.evaluate(r, b[1], final_state=False, **opts)
    right = replay.evaluate(r, changed, final_state=True, **opts)
    assert left.receipt == right.receipt and left.binding != right.binding
    assert right.changed and not left.changed
    assert changed["h"] == right.scored_questions != left.scored_questions
    with pytest.raises(ValueError, match="wrong_lamp_goal_trace"):
        replay.evaluate(r, b[1], final_state=True, **opts)
    changed["votes"][1][0] = "off"
    with pytest.raises(ValueError, match="wrong_lamp_goal_trace"):
        replay.evaluate(r, changed, final_state=True, **opts)


@pytest.mark.parametrize("calls", [0, 2])
def test_review_requires_exactly_one_bound_batch(replay, monkeypatch, calls):
    labels, _, new = trio(replay.audit)
    _, b = votes(replay.audit, labels)
    r = labels[0]["record"]
    opts = _mock(replay, monkeypatch, r, new[0], calls=calls)
    with pytest.raises(ValueError, match="lamp_goal"):
        replay.evaluate(r, b[0], final_state=False, **opts)


@pytest.mark.parametrize(
    ("labels", "single", "veto"),
    [
        ((0, 0, None), False, True),
        ((0, None, 1), False, False),
        ((0, None, 1), True, True),
        ((1, 1, 1), False, False),
        ((2, 2, 2), False, False),
        ((None, None, None), True, False),
    ],
)
def test_omission_vote_cannot_add_actions(replay, labels, single, veto):
    import home_base_pair_conflict as gap

    e = gap.edits
    models = tuple(head(e, e.KIND_VERSION, label, i) for i, label in enumerate(labels))
    guard = gap.build(models, single_objection=single)
    inputs, _, plans = trio(replay.audit)
    before = deepcopy(plans)
    for i, (row, p) in enumerate(zip(inputs, plans, strict=True)):
        view = guard(row["record"], p)
        if i == 0:
            assert view.votes == labels
        else:
            assert view.votes == ()
        if i == 0 and veto:
            assert view.receipt["plan"]["route"] == "stop"
            assert view.receipt["plan"]["steps"] == view.receipt["explicit_preserve"] == []
            assert not view.receipt["plan"]["executed"]
        else:
            assert view.receipt == p
    assert plans == before
    with pytest.raises(ValueError, match="duplicate_withdrawal"):
        gap.build((models[0],) * 3)
    with pytest.raises(ValueError, match="invalid_omission"):
        gap.build(models, single_objection=1)
    plans[0]["plan"]["executed"] = True
    with pytest.raises(ValueError, match="expected_offline"):
        guard(inputs[0]["record"], plans[0])


@pytest.mark.parametrize("variant", [False, True])
def test_strict_first_pass_keeps_recovery_as_separate_evidence(replay, variant):
    import home_base_pair_conflict as gap

    inputs, _, results = trio(replay.audit)
    r = inputs[0]["record"]
    recovered = deepcopy(results[0])
    batch = replay.questions(r, final_state=variant)

    def trial(scope, op):
        choices = (scope, op, "preserve", "named_now")
        scores = [
            [float(option == code) for option in question["codes"]]
            for question, code in zip(batch, choices, strict=True)
        ]
        return replay.score_batch(batch, lambda _: (scores, 10), turn_review=True)

    original = trial("stop", "on")
    blocked = gap.require_first_pass(r, recovered, original, final_state=variant)
    assert recovered == results[0]
    assert blocked.receipt["plan"]["route"] == "stop"
    assert blocked.receipt["plan"]["abstained"] == "first_pass_stopped"
    assert blocked.receipt["plan"]["steps"] == blocked.receipt["plan"]["preserve"] == []
    passed = gap.require_first_pass(r, recovered, trial("one", "on"), final_state=variant)
    assert passed.receipt == recovered and passed.binding != blocked.binding
    with pytest.raises(ValueError, match="mismatched_score_receipt"):
        gap.require_first_pass(r, recovered, original, final_state=not variant)
    with pytest.raises(ValueError, match="unscored_recovered_operation"):
        gap.require_first_pass(r, recovered, trial("stop", "off"), final_state=variant)
    with pytest.raises(ValueError, match="inconsistent_reviewed_write"):
        gap.require_first_pass(r, recovered, trial("one", "off"), final_state=variant)
    with pytest.raises(ValueError, match="invalid_score_receipt"):
        gap.require_first_pass(r, recovered, dict(original, ms=100), final_state=variant)
