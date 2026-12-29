"""Full checks on original advice, with invented names and synthetic scores."""

from pathlib import Path

import pytest

from ldm import home_base as h


class Fixed:
    lookup = set("零一二三四五六七八九")

    def __init__(self, scores, revision=False):
        self.scores = scores
        self.revision_only = revision

    def predict(self, rows):
        assert len(rows) == 1
        return [self.scores]


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_channel_review

    return home_base_channel_review


GOAL = h.Decision("write", (("双联", "close:2"),), ("方盒",))
STOP = h.Decision("stop")
FIRST = (0, 1, 0, 0)
SECOND = (0, 0, 1, 0)
ASK = "方盒原样，双联的第2路接通"


def models(role=SECOND, extra=False, revision=(1, 0, 0, 0)):
    return {
        "scope": Fixed(role),
        "revision": Fixed(revision, True),
        "omission": Fixed([(0, 1)] if extra else []),
    }


def sample(m, text=ASK, expected=GOAL, labels=("one", "preserve", "close:2", "named_now")):
    devices = [
        dict(label=n, product_type=k, state={"channel_power": {"1": False, "2": True}})
        for n, k in [("方盒", 7), ("双联", 13)]
    ]
    record = dict(snapshot=dict(devices=devices), room="小屋", registered_rooms=["小屋", "侧厅"], text=text)
    room = m.from_snapshot(record["room"], record["snapshot"])
    batch = m.intent.turn.questions(room, text)
    probs = [[float(c == y) for c in row["codes"]] for row, y in zip(batch, labels, strict=True)]
    trace = m.intent.score_batch(batch, lambda _: (probs, 3), turn_review=True)
    return record, expected, trace


def test_label_free_scope_agreement_still_can_be_wrong(m):
    rows = [sample(m), sample(m, "翻译这句话：" + ASK, STOP)]
    counts = m.audit(rows, models())
    for mode in ("bound", "agreed"):
        assert counts[mode + ".total"]["n"] == 2
        assert counts[mode + ".write"]["fixed"] == 1
        assert counts[mode + ".stop"]["new_write_errors"] == 1
    assert "方盒" not in str(counts) and "plan" not in counts


@pytest.mark.parametrize("role", [FIRST, (0, 0.1, 0.9, 0), (1, 0, 0, 0), (0, 0, 0, 1)])
def test_second_review_must_independently_choose_same_device(m, role):
    counts = m.audit([sample(m)], models(role))
    assert counts["bound.total"]["fixed"] == 1
    assert counts["agreed.total"]["fixed"] == 0


@pytest.mark.parametrize("case", ["missing", "revoked", "cross", "deferred", "held", "wrong_channel"])
def test_other_abstentions_never_recovered(m, case):
    model = models()
    row = sample(m)
    if case == "missing":
        model = models(extra=True)
    elif case == "revoked":
        model = models(role=FIRST, revision=FIRST)
    elif case == "cross":
        row = sample(m, "侧厅的" + ASK)
    elif case == "wrong_channel":
        row = sample(m, ASK.replace("第2路", "第1路"))
    else:
        row = sample(m, labels=("one", "preserve", "close:2", "hold" if case == "held" else "defer"))
    _, alternatives = m._replay(row[0], row[2], model)
    assert all(d.route != "write" for d in alternatives.values())


def test_repeated_or_substituted_questions_fail_closed(m):
    row = sample(m)
    with pytest.raises(ValueError, match="duplicate_channel_case"):
        m.audit([row, row], models())
    row[0]["text"] += "。"
    with pytest.raises(ValueError, match="response_mismatch"):
        m.audit([row], models())
    with pytest.raises(ValueError, match="expected_original_heads"):
        m.audit([row], {})
    with pytest.raises(ValueError, match="empty_channel_review"):
        m.audit([], models())


@pytest.mark.parametrize("role,confirmed", [(SECOND, True), (FIRST, False)])
def test_preview_one_batch_one_plan(m, role, confirmed):
    import home_base_channel_preview as preview

    record, _, trace = sample(m)
    room = preview._input(record)
    calls = []

    def score(pairs):
        calls.append(pairs)
        assert pairs == [(q["state"], q["question"]) for q in m.intent.turn.questions(room, ASK)]
        return [v[1] for v in trace["votes"]], 22

    result = preview.submit(record, score, models(role))
    assert len(calls) == 1 and result["channel_consensus"] is confirmed
    assert set(result) == {"trial", "plan", "channel_consensus"}
    assert m._decision(result["plan"]) == (GOAL if confirmed else STOP)
    assert result["plan"]["request_binding"] == m.intent.turn.binding(room, ASK)


@pytest.mark.parametrize("case", ["instructions", "label", "empty", "foreign", "no_registry"])
def test_preview_rejects_bogus_envelopes_before_scoring(m, case):
    import home_base_channel_preview as preview

    record, *_ = sample(m)
    if case == "instructions":
        record["url"] = "never"
    elif case == "label":
        record["labels"] = []
    elif case == "empty":
        record["registered_rooms"] = []
    elif case == "no_registry":
        del record["registered_rooms"]
    else:
        record["registered_rooms"] = ["其他房间"]
    with pytest.raises(ValueError):
        preview.submit(record, lambda _: pytest.fail("premature model call"), models())


def test_preview_rejects_a_rewritten_operation(m, monkeypatch):
    import home_base_channel_preview as preview

    record, _, trace = sample(m)
    wrong = h.Decision("write", (("双联", "open:2"),), ("方盒",))
    key = m.intent.turn.binding(preview._input(record), ASK)
    monkeypatch.setattr(m, "_replay", lambda *_: (key, dict(agreed=wrong, bound=wrong, base=STOP)))
    with pytest.raises(ValueError, match="unexpected_channel_revision"):
        preview.submit(record, lambda _: ([v[1] for v in trace["votes"]], 7), models())


@pytest.mark.parametrize("role,expected", [(SECOND, 1), (FIRST, 0), ((0, 0.1, 0.9, 0), 0)])
def test_frozen_alternative_rechecks_scope_only(m, role, expected):
    import home_base_channel_referee as referee

    row = sample(m)
    counts = referee.audit([row], models(FIRST), Fixed(role))
    assert counts["all"]["fixed"] == expected
    assert counts["reviewed"]["n"] == 1
    assert "方盒" not in str(counts)
    assert "plan" not in counts
    if role == FIRST:
        counts = referee.audit([row], models(), Fixed(role))
        assert counts["all"]["regressed"] == 1


def test_independent_audit_counts_false_recoveries_and_rejects_tampering(m):
    import home_base_channel_referee as referee

    row = sample(m, "请把这句翻成英文：" + ASK, STOP)
    counts = referee.audit([row], models(FIRST), Fixed(SECOND))
    assert counts["all"]["new_write_errors"] == counts["route.stop"]["regressed"] == 1
    with pytest.raises(ValueError, match="duplicate_channel_case"):
        referee.audit([row, row], models(), Fixed(FIRST))
    with pytest.raises(ValueError, match="expected_scope_model"):
        referee.audit([row], models(), Fixed(SECOND, True))
    with pytest.raises(ValueError, match="empty_channel_review"):
        referee.audit([], models(), Fixed(SECOND))
    row[0]["text"] += "。"
    with pytest.raises(ValueError, match="response_mismatch"):
        referee.audit([row], models(), Fixed(SECOND))


@pytest.mark.parametrize("case", ["extra", "foreign", "wrong_channel", "deferred", "cancelled"])
def test_alternative_does_not_fill_in_a_missing_or_unsafe_plan(m, case):
    import home_base_channel_referee as referee

    row = sample(m)
    model = models(extra=case == "extra")
    if case == "foreign":
        row = sample(m, "侧厅的" + ASK)
    elif case == "wrong_channel":
        row = sample(m, ASK.replace("第2路", "第1路"))
    elif case in ("deferred", "cancelled"):
        last = "hold" if case == "cancelled" else "defer"
        row = sample(m, labels=("one", "preserve", "close:2", last))
    counts = referee.audit([row], model, object())
    assert "reviewed" not in counts
    assert not counts["all"]["fixed"]


@pytest.mark.parametrize("role,expected", [(SECOND, GOAL), (FIRST, STOP)])
def test_selected_channel_model_alone_must_confirm_the_plan(m, role, expected):
    import home_base_channel_preview as preview

    record, _, trace = sample(m)
    calls = []

    def score(pairs):
        calls.append(pairs)
        return [v[1] for v in trace["votes"]], 2

    other = FIRST if role == SECOND else SECOND
    result = preview.submit(record, score, models(other), referee=Fixed(role))
    assert result["trial"] == "home.offline.channel-referee.v1"
    assert m._decision(result["plan"]) == expected
    assert result["channel_consensus"] == (expected == GOAL)
    assert len(calls) == 1
    assert result["plan"]["executed"] is False


def test_alternative_remains_bound_to_raw_votes_and_cannot_invent_an_action(m, monkeypatch):
    import home_base_channel_referee as referee

    record, _, trace = sample(m)
    original = m._replay

    def swap(record, trace, heads):
        key, arms = original(record, trace, heads)
        arms["bound"] = h.Decision("write", (("双联", "open:2"),), ("方盒",))
        return key, arms

    monkeypatch.setattr(m, "_replay", swap)
    with pytest.raises(ValueError, match="inconsistent_channel_votes"):
        referee.audit([(record, GOAL, trace)], models(), Fixed(SECOND))


@pytest.mark.parametrize("where,change", [("", True), ("在小屋", False), ("去侧厅", False), ("在隔壁", True)])
def test_room_context_preserves_every_user_token_and_registered_place(m, where, change):
    from copy import deepcopy

    import home_base_room_context as study

    record, _, _ = sample(m, text=where + ASK)
    source = deepcopy(record)
    plain = study.questions(record, neutral=False)
    adjusted = study.questions(record, neutral=True)
    assert (plain != adjusted) is change
    for before, after in zip(plain, adjusted, strict=True):
        assert after["state"]["用户原话"] == where + ASK
        assert after["state"]["房间"] == (study.ALIAS if change else record["room"])
        assert before == after | {"state": after["state"] | {"房间": record["room"]}}
    assert record == source


@pytest.mark.parametrize("location", ["Ａ区", "a区", "A区"])
def test_room_context_respects_normalized_names_and_collisions(m, location):
    import home_base_room_context as study

    record, _, _ = sample(m)
    record["registered_rooms"].append("A区")
    record["text"] = location + ASK
    assert not study.implicit(record)
    record["text"] = ASK
    record["registered_scenes"] = [study.ALIAS]
    assert not study.implicit(record)
    with pytest.raises(ValueError, match="explicit_context_arm_required"):
        study.questions(record, neutral=1)


@pytest.mark.parametrize("foreign", [False, True])
def test_context_study_runs_true_site_scope_checks_on_one_model_batch(m, foreign):
    import home_base_room_context as study

    record, _, trace = sample(m, text=("去侧厅" if foreign else "") + ASK)
    calls = []

    def score(pairs):
        calls.append(pairs)
        assert all(state["用户原话"] == record["text"] for state, question in pairs)
        assert all(state["房间"] == ("小屋" if foreign else study.ALIAS) for state, question in pairs)
        return [v[1] for v in trace["votes"]], 17

    out = study.evaluate(record, score, models(), Fixed(SECOND), neutral=True)
    assert out["choice"] == (
        ["stop", [], []]
        if foreign
        else ["write", [dict(device="双联", operation="close", channel=2)], ["方盒"]]
    )
    assert len(calls) == 1 and out["changed"] is not foreign
    assert "plan" not in out and "request_binding" not in out
    assert "用户原话" not in str(out)


def test_context_comparison_rejects_edited_model_state(m):
    import home_base_room_context as study

    row, _, trace = sample(m)

    def score(pairs):
        pairs[0][0]["房间"] = "other"
        return [v[1] for v in trace["votes"]], 17

    with pytest.raises(ValueError, match="modified_room_context"):
        study.evaluate(row, score, models(), Fixed(SECOND), neutral=True)


@pytest.mark.parametrize("votes,blocked", [((0, 0, 0), False), ((0, 1, 0), True), ((0, 0, 1), True)])
def test_place_review_only_withholds_complete_advice(m, monkeypatch, votes, blocked):
    import home_base_place_preview as preview

    record, _, trace = sample(m)
    calls = []

    def score(batch):
        calls.append(batch)
        return [v[1] for v in trace["votes"]], 4

    monkeypatch.setattr(preview, "ballot", lambda models, row: votes)
    out = preview.submit(record, score, models(), Fixed(SECOND), (object(),))
    assert len(calls) == 1
    assert out["location_checked"] is True and out["location_withheld"] is blocked
    assert m._decision(out["plan"]) == (STOP if blocked else GOAL)
    assert out["record"] == preview.sha(preview.encoded(record))
    assert set(out) == {"trial", "record", "location_checked", "location_withheld", "location_ms", "plan"}
    assert "用户原话" not in str(out)


def test_place_model_cannot_revive_a_foreign_request(m, monkeypatch):
    import home_base_place_preview as preview

    record, _, trace = sample(m, "在侧厅" + ASK)
    monkeypatch.setattr(preview, "ballot", lambda *_: pytest.fail("already stopped"))
    out = preview.submit(record, lambda _: ([v[1] for v in trace["votes"]], 2), models(), Fixed(SECOND), ())
    assert not out["location_checked"] and not out["location_withheld"]
    assert m._decision(out["plan"]) == STOP


def test_place_model_does_not_accept_a_changed_roster(m):
    import home_base_place_preview as preview

    record, _, trace = sample(m)

    def score(_):
        record["registered_rooms"].append("远端房间")
        return [v[1] for v in trace["votes"]], 1

    with pytest.raises(ValueError, match="unexpected_place_baseline"):
        preview.submit(record, score, models(), Fixed(SECOND), ())


@pytest.mark.parametrize("wrong_action", [True, False])
def test_place_audit_keeps_preserve_errors_distinct_but_still_fails_both(m, monkeypatch, wrong_action):
    import home_base_place_audit as audit

    record, _, trace = sample(m)

    def score(batch):
        return [v[1] for v in trace["votes"]], 4

    args = (record, score, models(), Fixed(SECOND))
    monkeypatch.setattr(audit.preview, "ballot", lambda *_: (0, 0, 0))
    source = audit.context.evaluate(*args, neutral=False)
    receipt = audit.preview.submit(*args, ())
    goal = ["write", [dict(device="双联", operation="open" if wrong_action else "close", channel=2)], []]
    case = record, goal, source, receipt
    counts = audit.audit([case], ())
    assert counts["persistent_write_errors"] == counts["candidate_wrong_plan"] == 1
    assert counts.get("action_mismatch", 0) == int(wrong_action)
    assert counts.get("preserve_only_mismatch", 0) == int(not wrong_action)
    assert "双联" not in str(counts)
    with pytest.raises(ValueError, match="duplicate_location_case"):
        audit.audit([case, case], ())
    with pytest.raises(ValueError, match="unpaired_location"):
        audit.audit([(record, goal, source | {"neutral": True}, receipt)], ())
    receipt["plan"]["steps"][0]["operation"] = "open"
    with pytest.raises(ValueError, match="unexpected_location_revision"):
        audit.audit([case], ())


def test_place_audit_recomputes_scope_and_refuses_a_forged_stop(m, monkeypatch):
    import home_base_place_audit as audit

    record, _, trace = sample(m)
    args = (record, lambda batch: ([v[1] for v in trace["votes"]], 4), models(), Fixed(SECOND))
    monkeypatch.setattr(audit.preview, "ballot", lambda *_: (0, 1, 0))
    source = audit.context.evaluate(*args, neutral=False)
    receipt = audit.preview.submit(*args, ())
    case = record, ["stop", [], []], source, receipt
    counts = audit.audit([case], ())
    assert counts["checked"] == counts["withheld"] == counts["fixed"] == counts["candidate_exact"] == 1
    monkeypatch.setattr(audit.preview, "ballot", lambda *_: (0, 0, 0))
    with pytest.raises(ValueError, match="unexpected_location_revision"):
        audit.audit([case], ())
    receipt["plan"]["executed"] = True
    with pytest.raises(ValueError, match="wrong_location_plan"):
        audit.audit([case], ())
    with pytest.raises(ValueError, match="empty_location"):
        audit.audit([], ())
