"""Synthetic magnitude tests. No service, production weights or hardware."""

from copy import deepcopy
from pathlib import Path

import pytest
from test_home_base_request_kit import contact, panel, planner, prepared, record  # noqa: F401

from ldm import home_base as h

ROOM = h.Room("小区", tuple(h.Device(name, "lamp") for name in ("灯带2", "甲灯", "二成灯")))


@pytest.fixture
def q(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_quantity_preview

    return home_base_quantity_preview


@pytest.mark.parametrize(
    "text,digits,values",
    [
        ("甲灯亮度调到二成", "甲灯亮度调到20%", (("甲灯", 20),)),
        (
            "灯带2亮度改为两成，甲灯设到百分之七十六",
            "灯带2亮度改为20%，甲灯设到76%",
            (("灯带2", 20), ("甲灯", 76)),
        ),
        (
            "二成灯亮度调至百分之九十，甲灯调到50％",
            "二成灯亮度调至90%，甲灯调到50％",
            (("二成灯", 90), ("甲灯", 50)),
        ),
        ("甲灯设成65%，灯带2调到九成亮", "甲灯设成65%，灯带2调到90%亮", (("甲灯", 65), ("灯带2", 90))),
        ("甲灯调到七成，灯带2调到七成", "甲灯调到70%，灯带2调到70%", (("甲灯", 70), ("灯带2", 70))),
    ],
)
def test_actual_user_message_remains_in_every_model_question(q, text, digits, values):
    result = q.amounts(ROOM, text)
    assert result == q.Amounts(digits, values)
    batch, numeric = q._questions(ROOM, text, result)
    assert numeric == q.turn.questions(ROOM, digits)
    for i, (a, b) in enumerate(zip(batch, numeric, strict=True)):
        assert a["state"]["用户原话"] == text
        assert a["state"] | {"用户原话": digits} == b["state"]
        assert a["codes"] == b["codes"]
        expected = b["question"] if i else b["question"] | {"question": q._BRIGHTNESS_SCOPE}
        assert a["question"] == expected
    assert all("brightness:" + str(value) in batch[1]["codes"] for _, value in values)


@pytest.mark.parametrize(
    "text",
    [
        "甲灯调亮两成",
        "甲灯亮度降低百分之五十",
        "甲灯比原来高三成",
        "甲灯调到六成以上",
        "甲灯调到六成左右",
        "甲灯调到七成半",
        "甲灯调到六成，改到三成",
        "灯带2调到三成，灯带2改成两成",
        "调到六成的甲灯打开",
        "灯带2调到两成，甲灯调低30%",
        "甲灯调到六成，灯带2调到200%",
        "甲灯调到七成，灯带2调到60%上下",
        "甲灯调到六成，灯带2调到4000K",
        "甲灯设成六成，灯带2亮度调至七成，二成灯别动",
        "甲灯调到50%",
        "关闭甲灯",
        "打开二成灯",
    ],
)
def test_no_added_choice_when_binding_is_unclear_or_already_numeric(q, text):
    assert q.amounts(ROOM, text) is None


def test_only_lamp_values_no_additional_targets(q):
    room = h.Room("房间", (h.Device("帘", "curtain"), h.Device("灯", "lamp")))
    assert q.amounts(room, "帘开到七成") is None
    assert q.amounts(room, "灯调到八成，帘别动") is None
    assert q.amounts(ROOM, "甲灯调到三成，灯带2调到一半") is None


def test_refuse_shift_to_renamed_device(q):
    room = h.Room("屋", (h.Device("灯", "lamp"), h.Device("60%亮", "lamp")))
    assert q.amounts(room, "灯调到六成亮") is None


def test_source_binding_and_single_model_call(q, prepared, monkeypatch):  # noqa: F811
    kit, model, root, pin, rev, members = prepared
    parent = kit.seal(model, root, pin, rev, members, check_count=True)
    expected = q.digest(parent)
    with pytest.raises(ValueError, match="amount_runtime_mismatch"):
        q.verify(model, root, parent, "0" * 64)
    report = q.verify(model, root, parent, expected)
    assert report["device_commands"] == 0 and report["mode"] == "advice"
    assert report["parent"] == parent and report["digest"] == expected
    calls = []

    def score(xs):
        calls.append(xs)
        assert all(a["用户原话"] == rec["text"] for a, b in xs)
        assert "亮度设为60%" in xs[1][1]["options"]
        return [
            [float(x == item) for x in row["options"]]
            for (_, row), item in zip(
                xs, [h._ROUTES["stop"], "暂不处理", q.turn._OPTIONS["hold"]], strict=True
            )
        ], 3

    monkeypatch.setattr(kit.edits.core.contact.base.replay, "runtime", lambda *args: score)
    go = q.load(model, root, parent, expected)
    rec = record()
    results = []
    for value in ["百分之六十", "六成"]:
        rec["text"] = "甲灯调到" + value
        prev = deepcopy(rec)
        v = go(rec)
        assert v["record"] == q.sha(q.encoded(rec)) and rec == prev
        assert v["trial"] == q.VERSION and v["plan"]["route"] == "stop"
        assert not v["plan"]["steps"] and v["plan"]["executed"] is False
        results.append(v)
    a, b = results
    assert len(calls) == 2
    assert a["review_binding"] == b["review_binding"]
    assert (
        a["score_binding"] != b["score_binding"]
        and a["plan"]["request_binding"] != b["plan"]["request_binding"]
    )


def test_parent_with_disabled_count_review_is_rejected(q, prepared):  # noqa: F811
    kit, model, root, pin, rev, members = prepared
    parent = kit.seal(model, root, pin, rev, members, check_count=False)
    with pytest.raises(ValueError, match="invalid_amount_parent"):
        q.verify(model, root, parent, q.digest(parent))


def test_only_whole_matching_draft_can_survive(q):
    from ldm.home_base_yeelight import _step

    text = "甲灯设到两成，灯带2调到七成"
    args = q.amounts(ROOM, text)
    right = (("甲灯", "brightness:20"), ("灯带2", "brightness:70"))
    raw = h.Decision("write", right)
    for steps in (
        right,
        right[:1],
        (("甲灯", "brightness:70"), ("灯带2", "brightness:20")),
        (("甲灯", "brightness:20"), ("灯带2", "off")),
    ):
        plan = dict(
            mode="advice", executed=False, route="write", steps=[_step(*s) for s in steps], preserve=[]
        )
        assert q._allowed(ROOM, args, raw, plan) == (steps == right)
        assert q._allowed(ROOM, args, h.Decision("write", steps), plan) == (steps == right)
        plan["executed"] = True
        with pytest.raises(ValueError):
            q._allowed(ROOM, args, raw, plan)


@pytest.mark.parametrize("case", ["source", "changed", "missing", "twice", "binding", "vote"])
def test_cannot_substitute_typed_evidence(q, monkeypatch, case):
    request = record() | dict(text="甲灯调到七成")

    def stub(score, *args):
        def submit(rec):
            rm = q._input(rec)
            qs = q.turn.questions(rm, rec["text"])
            batch = [(a["state"], a["question"]) for a in qs]
            if case == "changed":
                batch[0][0]["用户原话"] = "其他内容"
            if case != "missing":
                score(batch)
            if case == "twice":
                score(batch)
            return dict(
                record=q.sha(q.encoded(rec)),
                review_ms=1,
                plan=dict(
                    mode="advice",
                    executed=False,
                    schema=q.turn.VERSION,
                    request_binding="wrong" if case == "binding" else q.turn.binding(rm, rec["text"]),
                    route="stop",
                    steps=[],
                    preserve=[],
                ),
            )

        return submit

    monkeypatch.setattr(q, "_pipeline", stub)

    def model(xs):
        if case == "source":
            request["text"] += "。"
        if case == "vote":
            return [[2]], 1
        return [[1.0] + [0.0] * (len(a["options"]) - 1) for _, a in xs], 1

    with pytest.raises(ValueError):
        q.build(model, {}, None, None)(request)
