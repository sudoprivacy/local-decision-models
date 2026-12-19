import pytest
from home_named_lamp_review import NamedLampReview, load_bundle
from home_named_lamp_validation import validation


@pytest.mark.parametrize("veto", ["original", "paired", None])
def test_role_fast_path_requires_both_final_task_views(monkeypatch, veto):
    review = NamedLampReview("test", {}, "scope", "paired", ("early", "middle"), original_tasks="original")
    assert not review._role_supported()
    review.layers = [16, 24, "last"]
    seen = []

    def inspect(features, views):
        seen.append((features, views))
        return views == veto

    monkeypatch.setattr("home_action_completeness.reject_one_step", inspect)
    assert review._role_supported() is (veto is None)
    assert seen == [("last", "original"), ("last", "paired")][:1 if veto == "original" else 2]
    review.original_tasks = None
    assert not review._role_supported()


def test_ordered_bundle_is_pinned_and_cannot_reuse_existing_task_views(monkeypatch):
    paths = list(range(10))
    hashes = [str(i) for i in paths]
    monkeypatch.setattr("home_named_lamp_power.load_named", lambda p, h: (p, h))
    monkeypatch.setattr("home_action_completeness.load_task_views", lambda p, h: list(zip(p, h, strict=True)))
    pairs = list(zip(paths, hashes, strict=True))
    assert load_bundle(paths, hashes, set()) == (pairs[0], pairs[7:], (pairs[1:4], pairs[4:7]))
    for p, h, prior in ((paths, hashes, {"3"}), (None, hashes, set()), (paths, None, set()),
                        (paths[:-1], hashes, set()), (paths, ["0"] * 10, set())):
        with pytest.raises(ValueError, match="ten distinct"):
            load_bundle(p, h, prior)


def test_named_configuration_cannot_skip_existing_object_review():
    from types import SimpleNamespace

    from home_decision_provider import Scorer

    for k in ("named_lamp_review", "named_lamp_review_sha256"):
        with pytest.raises(ValueError, match="requires the original"):
            Scorer(SimpleNamespace(**{k: ["ignored"] * 10}))


def test_unseen_pairs_are_disjoint():
    from collections import Counter

    samples = list(validation([]))
    assert Counter(kind for _, kind, _, _ in samples) == {"direct": 40, "setting": 64, "indirect": 40}
    with pytest.raises(ValueError, match="overlaps"):
        list(validation([samples[-1][-1]]))


def request(monkeypatch, vote="named/off", purpose="operate", selected="turn_off", layer_tasks=None):
    raw = "能帮我关一下书架灯吗"
    room = {"observed_at": "fixture", "devices": [
        {"product_type": 3, "display_name": name, "label": label, "online": True, "state": {"power": True}}
        for name, label in [("书架灯", "A"), ("灯带", "B")]]}
    monkeypatch.setattr("home_lamp_layer_review.review_layers", lambda *_: vote)
    review = NamedLampReview(raw, room, object(), "paired", layer_tasks)
    calls = []

    def prior(text, observed, choose, **opts):
        calls.append((text, observed, opts["panel_purpose"]))
        return {"target": "A", "action": "turn_off", "inference_ms": 200}

    plan = review.select(prior, raw, room, None, panel_purpose=purpose,
                         member_batch=lambda *_: ([selected, "preserve"], 7))
    return review, calls, {**plan, "mode": "advice", "executed": False, "observed_at": "fixture"}


@pytest.mark.parametrize("vote", ["named/off", None])
@pytest.mark.parametrize("veto", ["early", "middle", None])
def test_extra_support_never_introduces_a_new_action(monkeypatch, vote, veto):
    review, _, proposal = request(monkeypatch, vote=vote, layer_tasks=("early", "middle"))
    review.layers = [16, 24, "last"]
    seen = []

    def inspect(advice, captures, model):
        seen.append((model, captures[0]))
        return {**advice, "action": "clarify", "target": None} if model == veto else advice

    monkeypatch.setattr("home_action_completeness.review_lamp_advice", inspect)
    for change in ({"action": "clarify"}, {"target": "B"}, {"members": ["A"]}, {"target": "group"}):
        untouched = {**proposal, **change}
        assert review.check_support(untouched) is untouched
    assert not seen
    result = review.check_support(proposal)
    assert seen == [("early", 16), ("middle", 24)][:1 if veto == "early" else 2]
    if veto:
        assert result["target"] is None and result["action"] == "clarify"
    else:
        assert result is proposal


def test_layer_support_requires_a_complete_and_current_proposal(monkeypatch):
    for invalid in ((), (None, "middle"), ("early",), "early"):
        with pytest.raises(ValueError, match="layers"):
            request(monkeypatch, layer_tasks=invalid)
    review, _, plan = request(monkeypatch, layer_tasks=("early", "middle"))
    with pytest.raises(ValueError, match="captures"):
        review.check_support(plan)
    review.layers = [16, 24, "last"]
    for diff in ({"executed": True}, {"observed_at": "different"}, {"mode": "preview"}):
        with pytest.raises(ValueError, match="captures"):
            review.check_support({**plan, **diff})
    default, _, other = request(monkeypatch)
    assert default.check_support(other) is other


def test_new_projection_only_on_same_candidate_once(monkeypatch):
    review, calls, plan = request(monkeypatch)
    assert not calls and review.agreed
    assert review.task_views(plan, "prior") == "paired"
    assert review.task_views(plan, "prior") == "prior"
    with pytest.raises(ValueError, match="one selection"):
        review.select(None, review.text, review.room, None)


@pytest.mark.parametrize("diff", [
    {"target": "B"}, {"action": "turn_on"}, {"action": "clarify"}, {"action": "keep"},
    {"mode": "executed"}, {"executed": True}, {"observed_at": "another"},
    {"room_contact": True}, {"members": ["A"]},
])
def test_later_plan_change_keeps_original_check(monkeypatch, diff):
    review, _, plan = request(monkeypatch)
    assert review.task_views({**plan, **diff}, "prior") == "prior"
    assert review.task_views(plan, "prior") == "prior"
    assert not review.applied


@pytest.mark.parametrize("vote, purpose, selected", [
    ("hold/hold", "operate", "turn_off"), (None, "operate", "turn_off"),
    ("named/off", "operate", "turn_on"), ("named/on", "operate", "turn_off"),
    ("named/off", "read", "turn_off"), ("room/off", "operate", "turn_off"),
])
def test_same_plan_from_fallback_retains_old_check(monkeypatch, vote, purpose, selected):
    review, calls, plan = request(monkeypatch, vote, purpose, selected)
    assert len(calls) == 1 and calls[0] == (review.text, review.room, purpose)
    assert review.task_views(plan, "prior") == "prior"
    assert not review.agreed and not review.applied


def test_interleaved_identical_requests_do_not_share_their_review(monkeypatch):
    a, _, plan = request(monkeypatch)
    b, _, other = request(monkeypatch, vote=None)
    assert b.task_views(other, "prior") == "prior"
    assert a.task_views(plan, "prior") == "paired"
    for text, room in [(a.text + "谁说的", a.room), (a.text, dict(a.room))]:
        review = NamedLampReview(a.text, a.room, None, None)
        with pytest.raises(ValueError, match="one selection"):
            review.select(None, text, room, None)


@pytest.mark.parametrize("purpose", ["operate", "help", "text", "rule", "hold", "undo_latest", "read"])
def test_only_immediate_requests_enter_the_scoped_selector(monkeypatch, purpose):
    from unittest.mock import Mock

    import home_room_request_purpose as router

    room = {"observed_at": "2026-12-10T07:00:00Z", "devices": [
        {"label": "灯1", "product_type": 3, "online": True, "state": {"power": True}}]}
    history = [{"label": "灯1", "before": False, "after": True}]
    text = " 原始输入 "
    intent = Mock(side_effect=[(purpose, 3), ("recovery", 2)])
    original = Mock(return_value={"target": "灯1", "action": "read", "inference_ms": 8})
    monkeypatch.setattr(router, "select_room_action", original)
    scoped = Mock()
    scoped.select.return_value = {"target": "灯1", "action": "turn_off", "inference_ms": 17}
    action = router.select_purpose_action(text, room, history, "灯1", None, choose_purpose=intent,
                                          named_review=scoped, ground_panel=True)
    if purpose == "operate":
        assert scoped.select.call_count == 1 and scoped.select.call_args.args == (original, text, room, None)
        assert scoped.select.call_args.kwargs["panel_purpose"] == "operate"
        assert action == {"target": "灯1", "action": "turn_off", "inference_ms": 20}
        original.assert_not_called()
    else:
        scoped.select.assert_not_called()
        assert action["action"] not in ("turn_on", "turn_off")
