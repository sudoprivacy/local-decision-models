from types import SimpleNamespace

import numpy as np
import pytest
from home_decision_provider import Scorer
from home_named_lamp_review import NamedLampReview, attribution_context, load_attribution


def _views(v):
    return tuple((np.zeros(2), np.array([w, -1.0])) for w in (v, v, -v))


def test_layer_and_view_majorities_are_both_required():
    layers = (np.array([[1., 0.]]*3),) * 3
    assert attribution_context(layers, (_views(1), _views(-1), _views(1)))
    assert not attribution_context(layers, (_views(-1), _views(1), _views(-1)))
    with pytest.raises(ValueError, match="Incomplete"):
        attribution_context(layers[:2], (_views(1),)*3)
    with pytest.raises(ValueError):
        attribution_context((np.full((3, 2), np.nan), *layers[1:]), (_views(1),)*3)


def test_context_slot_order_and_overlap(monkeypatch):
    paths = list(range(18))
    pins = list(map(str, paths))
    monkeypatch.setattr("home_action_completeness.load_task_views", lambda p, h: tuple(zip(p, h, strict=True)))
    context, task = load_attribution(paths, pins, {"old"})
    assert len(context) == len(task) == 3
    assert [pair for m in context + task for pair in m] == list(zip(paths, pins, strict=True))
    for p, h, earlier in ((paths, pins, {"9"}), (paths[1:], pins, set()), (paths, ["a"]*18, set())):
        with pytest.raises(ValueError, match="distinct"):
            load_attribution(p, h, earlier)


def test_requires_the_underlying_named_models():
    for key in ("lamp_attribution", "lamp_attribution_sha256"):
        with pytest.raises(ValueError, match="requires named"):
            Scorer(SimpleNamespace(**{key: [1]*18}))
    with pytest.raises(ValueError, match="all task"):
        NamedLampReview("x", {}, None, None, attribution=((), ()))


@pytest.mark.parametrize("speaker", [True, False])
@pytest.mark.parametrize("matches", [True, False])
def test_route_preserves_target_member_agreement_and_all_reviews(monkeypatch, speaker, matches):
    text = "请打开阅读灯"
    room = dict(observed_at="fresh", devices=[
        dict(product_type=3, label=name, display_name=name, online=True, state=dict(power=False))
        for name in ("阅读灯", "餐厅灯")])
    alt = (("c1", "c2", "c3"), ("s16", "s24", "sfinal"))
    review = NamedLampReview(text, room, object(), "final", ("early", "middle"), alt)
    review.layers = [16, 24, 32]
    monkeypatch.setattr("home_lamp_layer_review.review_layers", lambda *_: "named/on")
    monkeypatch.setattr("home_named_lamp_review.attribution_context", lambda *_: speaker)
    def fallback(*_, **kw):
        return dict(action="turn_on", target="阅读灯", inference_ms=15)
    plan = review.select(fallback, text, room, None, panel_purpose="operate",
                         member_batch=lambda *_: (["turn_on", "preserve" if matches else "turn_on"], 9))
    proposal = dict(plan, mode="advice", executed=False, observed_at="fresh")
    assert plan["target"] == "阅读灯" and plan["action"] == "turn_on"
    expected = ("sfinal" if speaker else "final") if matches else "original"
    assert review.task_views(proposal, "original") == expected
    assert review.task_views(proposal, "original") == "original"
    seen = []
    def checked(action, rep, view):
        seen.append(view)
        return action if len(seen) == 1 else dict(action, action="clarify", target=None)
    monkeypatch.setattr("home_action_completeness.review_lamp_advice", checked)
    assert review.check_support(proposal)["action"] == "clarify"
    assert seen == (["s16", "s24"] if speaker else ["early", "middle"])
    assert review.check_support(dict(proposal, action="clarify"))["action"] == "clarify"
