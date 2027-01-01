"""Synthetic controls for the isolated lamp-name experiment."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_sequence_names as names

    return names


def room(api, *names):
    return api.home.Room("测试间", tuple(api.home.Device(n, "lamp") for n in names))


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("mapping", ["SHORT", "NUMBERED"])
def test_preserve_name_boundaries_and_repeated_references(api, order, mapping):
    labels = ("檐下射灯", "灯带10", "灯带1")
    catalog = room(api, *labels[::order])
    aliases = getattr(api, mapping)
    text = "灯带10别调，檐下射灯先关，不对，檐下射灯要开。"
    candidate, question, names = api.question(catalog, text, aliases)
    a, b = aliases
    assert question == f"{a}别调，{b}先关，不对，{b}要开。"
    assert names == ("灯带10", "檐下射灯")
    assert api.seq._names(candidate, question) == aliases
    assert tuple(d.name for d in catalog.devices) == labels[::order]


def test_interchanging_aliases_does_not_cascade(api):
    view, text, names = api.question(room(api, *api.SHORT), "筒灯亮，射灯不动", api.SHORT)
    assert names == api.SHORT[::-1] and text == "射灯亮，筒灯不动"
    assert tuple(d.name for d in view.devices) == api.SHORT


@pytest.mark.parametrize(
    "aliases,text",
    [
        ("SHORT", "壁灯不动，开台灯，射灯也开"),
        ("NUMBERED", "壁灯2开，台灯不变"),
        ("NUMBERED", "灯带2关，壁灯关，台灯不改"),
    ],
)
def test_collisions_and_missing_token_boundary(api, aliases, text):
    with pytest.raises(ValueError, match="ambiguous_sequence_alias"):
        api.question(room(api, "壁灯", "台灯"), text, getattr(api, aliases))


def test_reject_unsupported_or_nonlamp_names(api):
    lamps = room(api, "甲", "乙")
    with pytest.raises(ValueError, match="invalid_sequence_aliases"):
        api.question(lamps, "甲乙", ("点亮", "关上"))
    with pytest.raises(ValueError, match="expected_two_lamps"):
        api.question(lamps, "甲开", api.SHORT)
    mixed = api.home.Room("例", lamps.devices + (api.home.Device("帘", "curtain"),))
    with pytest.raises(ValueError, match="expected_two_lamps"):
        api.question(mixed, "甲开，帘不动", api.SHORT)


def test_restore_rejects_unmentioned_name_and_invalid_consensus(api):
    draft = api.seq.Draft("single", *api.SHORT, ("on",))
    other = api.seq.Draft("withdrawn")
    for bad in (
        api.seq.Comparison(draft, draft, None),
        api.seq.Comparison(draft, other, draft),
        api.seq.Comparison(other, draft, other),
    ):
        with pytest.raises(ValueError, match="inconsistent_sequence_vote"):
            api.restore(bad, api.SHORT, ("甲", "乙"))
    with pytest.raises(ValueError, match="wrong_sequence_entities"):
        api.restore(api.seq.Comparison(draft, draft, draft), api.NUMBERED, ("甲", "乙"))
    with pytest.raises(ValueError, match="invalid_sequence_names"):
        api.restore(api.seq.Comparison(draft, draft, draft), api.SHORT, ("甲", "甲"))


@pytest.mark.parametrize("response", ["on", "off", "reverse", "disagree", "withdrawn", "ordered"])
def test_only_original_plan_can_survive(api, response):
    source = dict(
        room="演示间",
        snapshot=dict(devices=[dict(label=n, product_type=3, state={}) for n in ("竹影灯", "白玉灯")]),
    )
    record = dict(source, text="白玉灯不动，打开竹影灯吧")
    before = deepcopy(record)
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=23,
        preserve=["白玉灯"],
        steps=[dict(device="竹影灯", operation="on")],
        route="write",
        request_binding="a" * 64,
    )
    original = deepcopy(plan)
    calls = []

    def original_proposal(s, r):
        assert s == source and r == before
        return plan, 1, 0

    def classify(view, question):
        a, b = (dev.name for dev in view.devices)
        assert question == f"{a}不动，打开{b}吧"
        calls.append((a, b))
        draft = api.seq.Draft("single", b, a, ("on",))
        if response == "reverse":
            draft = api.seq.Draft("single", a, b, ("on",))
        elif response == "off":
            draft = api.seq.Draft("single", b, a, ("off",))
        elif response == "ordered":
            draft = api.seq.Draft("ordered", b, a, ("off", "on"))
        elif response == "withdrawn":
            draft = api.seq.Draft("withdrawn")
        elif response == "disagree":
            return api.seq.Comparison(draft, api.seq.Draft("other"), None)
        return api.seq.Comparison(draft, draft, draft)

    def run(alias):
        callback = api.wrap(original_proposal, classify, "b" * 64, aliases=alias)
        out, batches, scopes = callback(source, record)
        assert batches == 1 and scopes == 0 and not out["executed"]
        if response == "on":
            assert out["route"] == "write"
            assert out["steps"] == original["steps"] and out["preserve"] == original["preserve"]
        else:
            assert out["route"] == "stop"
            assert not out["steps"] and not out["preserve"]
        return out["request_binding"]

    assert run(api.SHORT) != run(api.NUMBERED)
    assert record == before and plan == original
    assert calls == [api.SHORT, api.NUMBERED]


@pytest.mark.parametrize(
    ("kind", "states"),
    [("single", ("on",)), ("ordered", ("on", "off")), ("withdrawn", ()), ("uncertain", ()), ("other", ())],
)
def test_training_preserves_slot_and_number_of_actions(api, kind, states):
    pair = ("甲灯", "乙灯")
    draft = api.seq.Draft(kind, pair[1], pair[0], states) if states else api.seq.Draft(kind)
    before = "甲灯保持，打开乙灯，乙灯再关掉"
    text, renamed = api.training_example(room(api, *pair), before, draft, ("墙角落地灯", "客厅筒灯"))
    assert text == "墙角落地灯保持，打开客厅筒灯，客厅筒灯再关掉"
    if states:
        assert renamed == api.seq.Draft(kind, "客厅筒灯", "墙角落地灯", states)
    else:
        assert renamed == draft


def test_training_refuses_invalid_replacements_and_invented_roles(api):
    original = room(api, "甲", "乙")
    text = "开甲，乙不调"
    with pytest.raises(ValueError, match="invalid_training_names"):
        api.training_example(original, text, api.seq.Draft("other"), ("灯",))
    with pytest.raises(ValueError, match="ambiguous_name"):
        api.training_example(original, text, api.seq.Draft("other"), ("壁灯", "壁灯"))
    with pytest.raises(ValueError, match="wrong_sequence_entities"):
        api.training_example(original, text, api.seq.Draft("single", "甲", "丙", ("off",)), api.SHORT)


@pytest.mark.parametrize(("first", "second"), [(False, True), (True, False), (True, True)])
def test_pair_uses_both_readings_and_never_revives_a_stop(api, first, second):
    source = dict(
        room="演示",
        snapshot=dict(devices=[dict(label=n, product_type=3, state={}) for n in ("左灯", "右灯")]),
    )
    record = dict(source, text="请打开右灯，左灯照旧")
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=11,
        preserve=["左灯"],
        steps=[dict(device="右灯", operation="on")],
        route="write",
        request_binding="4" * 64,
    )

    def run(a, b):
        calls = []

        def classify(room, text):
            names = api.seq._names(room, text)
            calls.append(text)
            yes = first if len(calls) == 1 else second
            draft = api.seq.Draft("single", *names, ("on" if yes else "off",))
            return api.seq.Comparison(draft, draft, draft)

        paired = api.paired(
            lambda s, r: (deepcopy(plan), 1, 0),
            classify,
            classify,
            original_pin=a * 64,
            renamed_pin=b * 64,
            aliases=api.NUMBERED,
        )
        out, count, scope = paired(source, record)
        assert calls == [record["text"]] + (["请打开灯带1，灯带2照旧"] if first else [])
        assert count == 1 and scope == 0
        assert out["route"] == ("write" if first and second else "stop")
        assert out["steps"] == (plan["steps"] if first and second else [])
        assert out["preserve"] == (["左灯"] if first and second else [])
        assert not out["executed"]
        return out["request_binding"]

    assert len({run("a", "b"), run("b", "a"), run("a", "c")}) == 3
