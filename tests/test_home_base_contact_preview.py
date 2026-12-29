from copy import deepcopy
from pathlib import Path

import pytest
import torch


@pytest.fixture
def data(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contact_preview as app

    row = dict(
        room="木工间",
        registered_rooms=["木工间"],
        snapshot=dict(
            devices=[
                dict(label=d, product_type=m, state=dict(channel_power={"1": False, "2": True}))
                for d, m in [("东键", 13), ("北闸", 7)]
            ]
            + [dict(label="台灯", product_type=3, state={})]
        ),
        text="东键第1路接通，北闸第2路断开",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(359)
        chars = tuple(sorted("零一二三四五六七八九"))
        power, contact = (app.contacts.effects.EffectsHead(chars).eval() for _ in range(2))
        head = app.spans.Tagger(chars).eval()
    return (
        app,
        row,
        dict(heads={}, power=power),
        dict(omission=head, paired_place=(), contact_effects=contact),
    )


def configured(data, monkeypatch, *, verdict="agree", alter=None):
    app, row, models, extra = data
    calls = []

    def runner(score, **opts):
        def request(record):
            calls.append("special" if opts["heads"].get("omission") is extra["omission"] else "original")
            r = app.base.review.place.channel._input(record)
            pair = app.eligible(r, record["text"])
            steps = (
                [
                    dict(device="东键", operation="close", channel=1),
                    dict(device="北闸", operation="open", channel=2),
                ]
                if pair
                else []
            )
            plan = dict(
                schema=app.base.turn.VERSION,
                mode="advice",
                executed=False,
                route="write" if pair else "stop",
                steps=steps,
                preserve=[],
                request_binding=app.base.turn.binding(r, record["text"]),
                inference_ms=3.0,
            )
            result = dict(
                trial=app.base.VERSION, plan=plan, review_ms=0.25, record=app.sha(app.encoded(record))
            )
            if alter:
                alter(result)
            return result

        return request

    def inspect(r, t, act, head):
        assert head is extra["contact_effects"]
        calls.append("check")
        return verdict

    monkeypatch.setattr(app.base, "build", runner)
    monkeypatch.setattr(app.contacts, "inspect", inspect)
    return app.build(None, models, **extra), calls


@pytest.mark.parametrize(
    "text",
    [
        "台灯开起来",
        "东键第1路接通",
        "东键第1路接通，北闸保持",
        "台灯开，东键第1路断开",
        "东键和北闸背光都关掉",
    ],
)
def test_other_domains_keep_existing_review(data, monkeypatch, text):
    app, row, *_ = data
    preview, calls = configured(data, monkeypatch)
    out = preview(row | dict(text=text))
    assert calls == ["original"] and out["direction_check"] == "outside"
    assert not out["paired_contacts"] and not out["plan"]["executed"]


@pytest.mark.parametrize("reason", ["direction", "agree", "uncertain", "scope"])
def test_select_once_then_withhold_only_the_full_plan(data, monkeypatch, reason):
    app, row, *_ = data
    orig = deepcopy(row)
    preview, calls = configured(data, monkeypatch, verdict=reason)
    out = preview(row)
    assert out["trial"] == app.VERSION and calls == ["special", "check"] and row == orig
    assert out["paired_contacts"] and out["direction_check"] == reason
    plan = out["plan"]
    assert plan["executed"] is False and not plan["preserve"] and out["review_ms"] >= 0.25
    assert (plan["route"], len(plan["steps"])) == (("stop", 0) if reason == "direction" else ("write", 2))


@pytest.mark.parametrize(
    "alter",
    [
        lambda x: x.update(record="unknown"),
        lambda x: x["plan"].update(request_binding="other"),
        lambda x: x["plan"].update(executed=True),
    ],
)
def test_reject_mismatched_or_non_preview_outputs(data, monkeypatch, alter):
    preview, calls = configured(data, monkeypatch, alter=alter)
    with pytest.raises(ValueError):
        preview(data[1])
    assert calls == ["special"]


def test_separate_models_are_required(data):
    app, _, models, args = data
    with pytest.raises(ValueError, match="distinct_contact"):
        app.build(None, models, **(args | dict(contact_effects=deepcopy(models["power"]))))
    args["omission"].train()
    with pytest.raises(ValueError, match="frozen_span"):
        app.build(None, models, **args)
