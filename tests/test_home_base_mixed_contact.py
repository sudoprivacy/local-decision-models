from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture()
def sample(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_mixed_contact as mixed
    from home_base_turn import questions

    source = dict(
        room="示范间",
        registered_rooms=["示范间", "隔间"],
        snapshot=dict(
            devices=[
                dict(label="照明", product_type=3, state={}),
                dict(label="侧柜模块", product_type=7, state=dict(channel_power={"1": None, "2": None})),
                dict(label="双键", product_type=13, state=dict(channel_power={"1": None, "2": None})),
            ]
        ),
    )
    room = mixed.from_snapshot(source["room"], source["snapshot"])
    text = "照明不变，把侧柜模块第2路闭合"
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=1,
        request_binding="e" * 64,
        route="write",
        steps=[dict(device="侧柜模块", operation="close", channel=2)],
        preserve=["照明"],
    )

    def batch(ask):
        return [(q["state"], q["question"]) for q in questions(room, ask)]

    return mixed, room, text, plan, batch, source


def test_typed_question_keeps_whole_request_and_order(sample):
    m, r, t, p, b, _ = sample
    original = b(t)
    candidate = m.typed_role(r, t, original)
    assert candidate[2][0] == dict(
        房间="示范间",
        指定对象="继电器甲",
        点名对象={"照明": "灯", "继电器甲": "继电器"},
        用户原话="照明不变，把继电器甲第2路闭合",
    )
    assert candidate[2][1] == original[2][1]
    assert candidate[:2] + candidate[3:] == original[:2] + original[3:]
    assert original == b(t)
    text = "关掉双键背光和照明"
    assert m.typed_role(r, text, b(text))[1][0]["用户原话"] == "关掉开关面板甲背光和照明"


@pytest.mark.parametrize(
    "t",
    [
        "断开侧柜模块第1路",
        "请闭合双键第1路，断开侧柜模块第2路",
        "打开照明",
        "双键和照明。双键打开",
        "开关面板甲、双键、照明",
    ],
)
def test_not_a_unique_typed_view(sample, t):
    m, r, _, _, b, _ = sample
    assert m.typed_role(r, t, b(t)) == b(t)


def test_no_silent_role_or_choice_shift(sample):
    m, r, t, _, b, _ = sample
    rows = b(t)
    rows[2][1]["options"].reverse()
    with pytest.raises(ValueError, match="different_endpoint"):
        m.typed_role(r, t, rows)


@pytest.mark.parametrize(
    "votes", [("open", "close"), ("open", "open"), ("withhold", "other"), ("other", "close")]
)
@pytest.mark.parametrize("two", [True, False])
def test_veto_never_reverses_or_dispatches_a_partial_action(sample, votes, two):
    m, r, t, p, b, d = sample
    if two:
        p["preserve"] = []
        p["steps"].append(dict(device="照明", operation="off"))
        t = "关闭照明，把侧柜模块第2路闭合"
    before = deepcopy(p)
    actual, opp = m.confirm(p, r, t, d["registered_rooms"], lambda *_: votes)
    assert opp == votes and actual == dict(
        p, route="stop", preserve=[], steps=[], abstained="mixed_contact_direction"
    )
    assert before == p
    assert m.confirm(p, r, t, d["registered_rooms"], lambda *_: ("close", "close")) == (p, ("close", "close"))


@pytest.mark.parametrize("votes", [None, ("close",), ("close", "bogus"), ("open", "open", "open")])
def test_two_complete_votes_required(sample, votes):
    m, r, t, p, b, d = sample
    with pytest.raises(ValueError, match="opinions"):
        m.confirm(p, r, t, d["registered_rooms"], lambda *_: votes)


@pytest.mark.parametrize("fault", ["channel", "room", "name", "keep", "executed"])
def test_wrong_target_precedes_direction(sample, fault):
    m, r, t, p, b, d = sample
    if fault == "channel":
        p["steps"][0]["channel"] = 1
    if fault == "room":
        t = "隔间的" + t
    if fault == "name":
        p["steps"][0]["device"] = "双键"
    if fault == "keep":
        p["preserve"] = []
    if fault == "executed":
        p["executed"] = True
    with pytest.raises(ValueError):
        m.confirm(p, r, t, d["registered_rooms"], lambda *_: pytest.fail("unexpected vote"))


def test_does_not_promote_or_reuse(sample):
    m, r, t, p, b, d = sample

    def forbidden(*_):
        pytest.fail("unexpected vote")

    for plan, txt in [
        (dict(p, steps=[], preserve=[], route="stop"), t),
        (dict(p, preserve=[]), "把侧柜模块第2路闭合"),
        (dict(p, steps=[dict(device="侧柜模块", operation="backlight_on")]), "打开侧柜模块背光，照明不变"),
    ]:
        assert m.confirm(plan, r, txt, d["registered_rooms"], forbidden) == (plan, ())


def test_wrapper_binds_actual_model_input_and_both_votes(sample):
    m, r, t, p, b, d = sample

    def factory(score):
        def propose(src, record):
            score(b(record["text"]))
            return p, 1, 0

        return propose

    def run(typed, both):
        batches = []

        def vote(room, text):
            assert text == t and room == r
            return both

        check = m.wrap(factory, batches.append, vote, kit="a" * 64, parent="b" * 64, typed=typed)
        result, n, k = check(d, dict(d, text=t))
        assert (n, k) == (1, 0) and len(batches) == 1
        assert ("继电器甲" in batches[0][2][0]["用户原话"]) == typed
        return result

    plans = [
        run(typed, both)
        for typed in (False, True)
        for both in [("close", "close"), ("open", "close"), ("other", "withhold")]
    ]
    assert [item["route"] for item in plans] == ["write", "stop", "stop"] * 2
    assert len({item["request_binding"] for item in plans}) == 6
    assert p["request_binding"] == "e" * 64


@pytest.mark.parametrize(
    "text,selectors",
    [
        ("关掉双键背光和照明", []),
        ("麻烦合上双键一个触点，也开照明", []),
        ("麻烦合上双键第一个触点，也开照明", ["1"]),
        ("麻烦合上侧柜模块两个接点，也开照明", []),
        ("关照明，侧柜模块第2路断开", ["2"]),
        ("闭合双键第六路，照明保持原样", ["6"]),
        ("我要一会儿打开照明和双键第2路第2路", ["2", "2"]),
        ("打开照明，顺便解释双键第一路和第2路", ["1", "2"]),
    ],
)
def test_capability_adds_only_channel_facts(sample, text, selectors):
    m, room, _, _, batch, _ = sample
    data = batch(text)
    result = m.capability_role(room, text, data)
    for j, (before, after) in enumerate(zip(data, result, strict=True)):
        state, q = after
        assert state["用户原话"] == text and q == before[1]
        if state.get("指定对象") in ("双键", "侧柜模块"):
            assert state == {
                **before[0],
                "用户指定路号": selectors,
                "可用功能": ["打开自身背光", "关闭自身背光", "按路号闭合或断开触点"],
            }
        else:
            assert data[j] == after
    assert data == batch(text)


def test_capability_has_distinct_identity_and_checks_batch(sample):
    m, room, t, _, batch, _ = sample
    data = batch(t)
    data[1][1]["options"].reverse()
    with pytest.raises(ValueError, match="different_mixed"):
        m.capability_role(room, t, data)
    for text in ["照明开一下", "关双键背光，侧柜模块不动", "照明和双键打开，照明还是别动了"]:
        assert m.capability_role(room, text, batch(text)) == batch(text)
    args = ("a" * 64, "b" * 64)
    assert (
        len(
            {
                m.variant(*args, typed=x, capabilities=y)
                for x, y in [(False, False), (False, True), (True, False)]
            }
        )
        == 3
    )
    with pytest.raises(ValueError, match="incompatible"):
        m.variant(*args, typed=True, capabilities=True)


def test_enrichment_never_retries_or_changes_delay_check(sample):
    m, _, t, p, batch, doc = sample
    calls = []
    timing = [({"time": "later"}, {"kind": "delay"})]

    def make(score):
        def propose(source, record):
            score(batch(t))
            score(timing)
            return dict(p, route="stop", steps=[], preserve=[]), 1, 1

        return propose

    callback = m.wrap(
        make,
        calls.append,
        lambda *_: pytest.fail("write review"),
        kit="a" * 64,
        parent="b" * 64,
        capabilities=True,
    )
    out, n, k = callback(doc, dict(doc, text=t))
    assert (n, k, out["route"]) == (1, 1, "stop")
    assert len(calls) == 2 and calls[1] == timing
    assert calls[0][2][0]["用户指定路号"] == ["2"]
