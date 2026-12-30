"""One frozen score table drives both reviewers. No device or model service."""

from copy import deepcopy
from pathlib import Path

import pytest

from ldm.home_base import Decision


@pytest.fixture
def kit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_review_compare as rc

    digits = tuple(sorted("零一二三四五六七八九"))
    args = {}
    for name in ("original_place", "paired_place"):
        args[name] = tuple(rc.place.place.spans.Tagger(digits).eval() for _ in range(3))
    args["scope"] = tuple(rc.direction.effects.roles.RoleHead(digits).eval() for _ in range(3))
    args["power"] = rc.direction.effects.EffectsHead(digits).eval()
    return rc, args


def trial(
    rc,
    args,
    monkeypatch,
    *,
    text="点亮柜灯，墙灯别调",
    codes=("one", "on", "preserve", "named_now"),
    weak=False,
):
    row = dict(
        room="茶屋",
        registered_rooms=["茶屋"],
        text=text,
        snapshot={"devices": [dict(label=x, product_type=3, state={}) for x in ("柜灯", "墙灯", "落地灯")]},
    )
    room = rc.place.channel._input(row)
    qs = rc.place.channel.turn.questions(room, text)
    ps = [[int(c == v) for c in q["codes"]] for q, v in zip(qs, codes, strict=True)]
    if weak:
        ps[1] = [0.45 if v else 0.55 / (len(ps[1]) - 1) for v in ps[1]]
    trace = rc.place.channel.score_batch(qs, lambda _: (ps, 5), turn_review=True)
    raw = rc.place.channel.turn.resolve(room, text, codes)
    calls = []

    def replay(source, archive, heads):
        calls.append((source, archive))
        return rc.place.channel.turn.binding(room, text), dict(base=raw, bound=raw)

    monkeypatch.setattr(rc.baseline.channel, "_replay", replay)
    monkeypatch.setattr(rc.place, "ballot", lambda panel, item: (0,) * (len(item.positions) + 1))
    for model in args["scope"]:
        monkeypatch.setattr(model, "predict", lambda rows: [(0, 1, 0, 0)])
    monkeypatch.setattr(rc.direction, "compare", lambda *a: "agree")
    return rc.build({}, object(), **args), row, trace, calls


def test_single_table_cannot_activate_a_withheld_proposal(kit, monkeypatch):
    rc, args = kit
    run, row, trace, calls = trial(rc, args, monkeypatch, codes=("stop", "on", "preserve", "hold"))
    monkeypatch.setattr(rc.place, "ballot", lambda *_: pytest.fail("unneeded location vote"))
    got = run(row, trace)
    assert got.raw == got.draft == got.prior == got.candidate == Decision("stop")
    assert calls == [(row, trace)]
    with pytest.raises(ValueError, match="response_mismatch"):
        run(row | {"text": row["text"] + "。"}, trace)
    assert len(calls) == 1


def test_compared_arms_share_one_unchanged_proposal(kit, monkeypatch):
    rc, args = kit
    run, row, trace, calls = trial(rc, args, monkeypatch)
    origin = deepcopy((row, trace))
    chosen = Decision("write", (("柜灯", "on"),), ("墙灯",))
    for model in args["scope"][1:]:
        monkeypatch.setattr(model, "predict", lambda rows: [(1, 0, 0, 0)])
    got = run(row, trace)
    assert got.raw == got.draft == got.prior == chosen
    assert got.candidate_reason == "cancel" and got.candidate == rc.STOP
    assert len(calls) == 1 and (row, trace) == origin


@pytest.mark.parametrize("second,block", [(0.9, False), (0.91, True)])
def test_two_reviews_must_strongly_prefer_only_the_other_target(kit, monkeypatch, second, block):
    rc, args = kit
    old, row, trace, _ = trial(rc, args, monkeypatch)
    a, b, c = args["scope"]
    monkeypatch.setattr(a, "predict", lambda rows: [(0, 0, 1, 0)])
    monkeypatch.setattr(c, "predict", lambda rows: [(0, 1 - second, second, 0)])
    result = rc.build({}, object(), **args, check_opposite=True)(row, trace)
    assert result.raw == result.draft == result.prior == old(row, trace).candidate
    assert result.candidate == (rc.STOP if block else result.draft)
    assert result.candidate_reason == ("opposite_target" if block else "no_objection")
    with pytest.raises(ValueError, match="invalid_opposite_trial"):
        rc.build({}, object(), **args, check_opposite=1)


@pytest.mark.parametrize(
    "codes,preferences,conflict",
    [
        (("one", "on", "preserve", "named_now"), (3, 1, 3), True),
        (("one", "preserve", "off", "named_now"), (2, 3, 3), True),
        (("pair", "on", "off", "named_now"), (1, 2, 3), True),
        (("pair", "on", "off", "named_now"), (1, 3, 1), True),
        (("one", "on", "preserve", "named_now"), (0, 1, 3), False),
        (("pair", "on", "off", "named_now"), (1, 0, 3), False),
        (("pair", "on", "off", "named_now"), (1, 3, 3), False),
    ],
)
def test_count_trial_reuses_scores_and_can_only_withhold(kit, monkeypatch, codes, preferences, conflict):
    rc, args = kit
    old, row, trace, _ = trial(rc, args, monkeypatch, codes=codes)
    before = deepcopy((row, trace))
    observed = []

    def predict(rows, winner):
        observed.append(winner)
        return [tuple(int(i == winner) for i in range(4))]

    for model, choice in zip(args["scope"], preferences, strict=True):
        monkeypatch.setattr(model, "predict", lambda rows, c=choice: predict(rows, c))
    original = old(row, trace)
    assert original.candidate == original.draft and original.draft.route == "write"
    observed.clear()
    new = rc.build({}, object(), **args, check_opposite=True, check_count=True)(row, trace)
    assert observed == list(preferences)
    assert (row, trace) == before and new.raw == original.raw and new.draft == original.draft
    assert new.prior == original.prior
    assert new.candidate_reason == ("count_conflict" if conflict else "no_objection")
    assert new.candidate == (rc.STOP if conflict else original.candidate)


@pytest.mark.parametrize("second,block", [(0.90, False), (0.91, True)])
def test_count_evidence_requires_two_confident_votes(kit, monkeypatch, second, block):
    rc, args = kit
    _, row, trace, _ = trial(rc, args, monkeypatch)
    a, b, _ = args["scope"]
    monkeypatch.setattr(a, "predict", lambda rows: [(0, 0, 0, 1)])
    monkeypatch.setattr(b, "predict", lambda rows: [(0, 1 - second, 0, second)])
    got = rc.build({}, object(), **args, check_count=True)(row, trace)
    assert got.candidate == (rc.STOP if block else got.draft)
    with pytest.raises(ValueError, match="invalid_count_trial"):
        rc.build({}, object(), **args, check_count=1)


def test_count_conflict_does_not_hide_an_existing_objection(kit, monkeypatch):
    rc, args = kit
    _, row, trace, _ = trial(rc, args, monkeypatch, weak=True)
    for model in args["scope"][1:]:
        monkeypatch.setattr(model, "predict", lambda rows: [(0, 0, 0, 1)])
    got = rc.build({}, object(), **args, check_count=True, check_opposite=True)(row, trace)
    assert got.candidate == rc.STOP and got.candidate_reason == "low"


def test_count_review_keeps_unmentioned_lamp_group_out_of_pair_model(kit, monkeypatch):
    rc, args = kit
    _, row, trace, _ = trial(
        rc,
        args,
        monkeypatch,
        text="柜灯保持，墙灯和其余灯都关上",
        codes=("others/off", "preserve", "off", "except_now"),
    )
    for model in args["scope"]:
        monkeypatch.setattr(model, "predict", lambda rows: pytest.fail("not a named pair"))
    result = rc.build({}, object(), **args, check_count=True)(row, trace)
    assert result.candidate == Decision("write", (("墙灯", "off"), ("落地灯", "off")), ("柜灯",))


def test_count_review_runs_in_preview_without_another_9b_request(kit, monkeypatch):
    rc, args = kit
    import home_base_reviewed_preview as preview

    _, row, trace, _ = trial(rc, args, monkeypatch)
    for model in args["scope"][1:]:
        monkeypatch.setattr(model, "predict", lambda rows: [(0, 0, 0, 1)])
    calls = []

    def score(questions):
        calls.append(len(questions))
        return [probs for _, probs in trace["votes"]], trace["ms"]

    reply = preview.build(score, {}, object(), **args, check_count=True)(row)
    assert calls == [len(trace["votes"])]
    assert reply["plan"]["route"] == "stop" and reply["plan"]["executed"] is False
    assert reply["plan"]["steps"] == reply["plan"]["preserve"] == []


def test_use_each_requested_operation_not_first_probability(kit, monkeypatch):
    rc, args = kit
    run, row, trace, _ = trial(rc, args, monkeypatch, weak=True)
    got = run(row, trace)
    assert got.candidate_reason == "low" and got.candidate == rc.STOP and got.prior.route == "write"
    trace["votes"][1][0] = "off"
    with pytest.raises(ValueError, match="inconsistent_vote"):
        run(row, trace)


def test_ineligible_turn_uses_original_geography(kit, monkeypatch):
    rc, args = kit
    run, row, trace, _ = trial(rc, args, monkeypatch, text="打开柜灯", codes=("one", "on", "named_now"))

    def only_original(panel, item):
        assert panel is args["original_place"]
        return (0, 1)

    monkeypatch.setattr(rc.place, "ballot", only_original)
    got = run(row, trace)
    assert got.prior == got.candidate == rc.STOP
    assert got.prior_reason == got.candidate_reason == "location"


def test_paired_geography_is_separate_from_original(kit, monkeypatch):
    rc, args = kit
    run, row, trace, _ = trial(rc, args, monkeypatch)
    monkeypatch.setattr(rc.place, "ballot", lambda panel, item: (0, 0, int(panel is args["paired_place"])))
    got = run(row, trace)
    assert got.raw == got.prior and got.prior.route == "write"
    assert got.candidate == rc.STOP and got.candidate_reason == "location"


def test_reject_duplicate_or_trainable_reviewers(kit):
    rc, args = kit
    a, b, c = args["scope"]
    x, y, z = args["original_place"]
    for bad in (
        dict(scope=(a, b, deepcopy(b))),
        dict(scope=(a, b)),
        dict(paired_place=(x, y, deepcopy(x))),
        dict(original_place=(x, y, deepcopy(z).train())),
        dict(power=deepcopy(args["power"]).train()),
    ):
        with pytest.raises(ValueError):
            rc.build({}, object(), **(args | bad))


def sample_group(rc):
    rows = {}
    stem = "开柜灯，关墙灯，"
    for tag, ending in zip(
        rc.ENDINGS,
        ("只做后一个", "只做前一个", "都要", "算了", "这句话怎么写", "明年", "隔壁的", "本房的"),
        strict=True,
    ):
        rows[tag] = (
            dict(
                room="甲屋",
                registered_rooms=["甲屋"],
                text=stem + ending,
                snapshot={"devices": [dict(label=x, product_type=3, state={}) for x in ("柜灯", "墙灯")]},
            ),
            None,
        )
    return ("on", "off"), rows


def test_full_group_requires_all_endings_and_counts_wrong_targets(kit):
    rc, _ = kit
    actions, rows = sample_group(rc)
    answers = iter(rc._goals(("柜灯", "墙灯"), actions))
    calls = []

    def compare(row, trace):
        assert trace is None and "actions" not in row
        answer = next(answers)
        calls.append(1)
        d = Decision("write", (("柜灯", "on"),), ("墙灯",)) if len(calls) == 1 else answer
        return rc.Comparison(d, d, d, rc.STOP if len(calls) == 1 else d, "no_objection", "scope")

    counts = rc.audit_groups([(actions, rows)], compare)
    assert len(calls) == counts["requests"] == 8 and counts["groups"] == 1
    assert counts["prior_changed_protected"] == counts["prior_wrong_writes"] == 1
    assert counts["candidate_wrong_writes"] == counts["candidate_complete"] == 0
    assert counts["candidate_correct_writes"] == 3 and counts["candidate_exact"] == 7
    assert "柜灯" not in str(counts)


def test_contrast_groups_reject_holes_duplicates_and_mixed_catalogs(kit):
    rc, _ = kit

    def hold(*_):
        return rc.Comparison(rc.STOP, rc.STOP, rc.STOP, rc.STOP, "upstream", "upstream")

    actions, rows = sample_group(rc)
    for items in (
        [],
        [(actions, dict(list(rows.items())[1:]))],
        [(actions, rows)] * 2,
        [(("bad", "off"), rows)],
    ):
        with pytest.raises(ValueError):
            rc.audit_groups(items, hold)
    rows["here"][0]["registered_rooms"].append("第二间")
    with pytest.raises(ValueError, match="inconsistent_contrast_catalog"):
        rc.audit_groups([(actions, rows)], hold)
