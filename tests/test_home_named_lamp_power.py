from collections import Counter
from itertools import permutations

import pytest
from home_named_lamp_power import FIT, ROLES, TEST, bind_one, interpret, split

NAMES = ("展灯2", "展灯20", "吊灯", "工作灯")


def test_disjoint_fixture_families_and_balanced_directions():
    train, held = split()
    assert not set(FIT).intersection(TEST)
    assert (len(train), len(held)) == (1152, 288)
    for rows, names, others in [(train, FIT, TEST), (held, TEST, FIT)]:
        counts = Counter((s, d) for s, d, _ in rows)
        assert set(counts) == {(s, d) for s in ROLES for d in ("on", "off")} | {("hold", "hold")}
        for role in ROLES:
            assert counts[role, "on"] == counts[role, "off"]
        for _, _, text in rows:
            assert sum(name in text for name in names) == 1
            assert not any(name in text for name in others)


def test_reject_existing_replay_as_training_data():
    training, _ = split()
    with pytest.raises(ValueError):
        split([("new", "off", "  " + training[1][2])])


@pytest.mark.parametrize("raw", ["展灯 ２", "展灯2还有展灯2", "展 灯2号"])
def test_binding_is_only_catalog_identity(raw):
    assert bind_one(raw, NAMES) == 0
    assert bind_one("展灯20", NAMES) == 1


@pytest.mark.parametrize("text", ["找不到", "展灯22", "展灯２跟吊灯", "展灯2和展灯20"])
def test_skip_missing_or_compound_reference_even_with_vote(text):
    assert interpret(text, NAMES, "named/on") is None


@pytest.mark.parametrize("bad", [[], ["吊灯"], ["灯1", "灯 １"], ["灯1", "  "]])
def test_invalid_inventory(bad):
    with pytest.raises(ValueError):
        bind_one("灯1", bad)


@pytest.mark.parametrize("vote, expected", [
    ("named/on", {"展灯2"}), ("rest/off", {"展灯20", "吊灯", "工作灯"}), ("room/on", set(NAMES)),
])
def test_permuting_catalog_does_not_change_targets(vote, expected):
    for catalog in permutations(NAMES):
        op, indices = interpret("展灯２", catalog, vote)
        assert op == vote.split("/")[1]
        assert {catalog[i] for i in indices} == expected


def test_abstentions_and_incompatible_votes():
    assert interpret("展灯2", NAMES, None) is None
    assert interpret("展灯2", NAMES, "hold/hold") is None
    with pytest.raises(ValueError):
        interpret("展灯2", NAMES, "only/on")
    with pytest.raises(ValueError):
        interpret("展灯2", NAMES, "named/dim")


def test_named_readout_cannot_be_confused_with_a_series_readout(tmp_path):
    from itertools import product

    import numpy as np
    from home_lamp_layer_review import load_review, review_layers
    from home_lamp_layer_training import fit_review, save_review
    from home_named_lamp_power import fit_named, load_named

    def classes(roles):
        return [*product(roles, ("on", "off")), ("hold", "hold")]

    samples = np.broadcast_to(np.eye(7, 4096)[:, None, None, :], (7, 3, 3, 4096))
    named, series = tmp_path / "named.npz", tmp_path / "series.npz"
    named_digest = save_review(named, fit_named(samples, classes(ROLES)))
    series_digest = save_review(series, fit_review(samples, classes(("all", "except", "only"))))
    model = load_named(named, named_digest)
    assert [review_layers(x, model) for x in samples] == [f"{s}/{d}" for s, d in classes(ROLES)]
    with pytest.raises(ValueError, match="class order"):
        load_review(named, named_digest)
    with pytest.raises(ValueError, match="class order"):
        load_named(series, series_digest)
    with pytest.raises(ValueError, match="scope readout"):
        load_named(series, named_digest)


def _room():
    return {"devices": [{"product_type": 3, "online": True, "display_name": name,
                         "label": f"灯{i}", "state": {"power": False}} for i, name in enumerate(NAMES)]}


@pytest.mark.parametrize("purpose, vote", [
    ("hold", "named/on"), ("text", "named/on"), ("rule", "named/off"), ("read", "named/off"),
    ("operate", "room/on"), ("operate", "rest/off"), ("operate", None),
])
def test_never_substitute_a_named_candidate_for_another_intent(purpose, vote):
    from home_named_lamp_power import compare_named_candidate

    assert compare_named_candidate("展灯2", _room(), purpose, vote, lambda *_: pytest.fail()) == (None, 0)


@pytest.mark.parametrize("answers", [
    ["turn_off", "preserve", "preserve", "preserve"],
    ["turn_on", "turn_on", "preserve", "preserve"],
    ["preserve", "turn_on", "preserve", "preserve"],
    ["turn_on", "preserve", "preserve"],
    ["unclear"] * 4,
])
def test_ambiguous_or_conflicting_answers_retain_the_cost(answers):
    from home_named_lamp_power import compare_named_candidate

    result = compare_named_candidate("展灯2", _room(), "operate", "named/on", lambda *_: (iter(answers), 27))
    assert result == (None, 27)


def test_only_confirmed_registered_named_target_is_a_candidate():
    from home_named_lamp_power import compare_named_candidate

    text = "麻烦打开展灯20"

    def member(raw, names):
        assert raw == text and names == list(NAMES)
        return ["preserve", "turn_on", "preserve", "preserve"], 28

    room = _room()
    result = compare_named_candidate(text, room, "operate", "named/on", member)
    assert result == ({"target": "灯1", "action": "turn_on", "inference_ms": 28}, 28)
    room["devices"][1]["online"] = False
    assert compare_named_candidate(text, room, "operate", "named/on", lambda *_: pytest.fail()) == (None, 0)


def test_disputed_member_vote_does_not_reintroduce_expansion_via_fallback():
    from home_named_lamp_power import compare_with_fallback

    prior = {"action": "turn_on", "target": "group", "members": ["灯0", "灯1"], "inference_ms": 72}
    seen = []

    def old():
        seen.append(True)
        return prior

    def conflict(*_):
        return ["turn_on", "turn_on", "preserve", "preserve"], 65

    result = compare_with_fallback("展灯20都打开", _room(), "operate", "named/on", conflict, old)
    assert result == {"action": "clarify", "target": "clarify", "inference_ms": 137}
    assert seen == [True] and prior["inference_ms"] == 72
    assert compare_with_fallback("开两盏展灯", _room(), "operate", None, None, old) == prior
    assert compare_with_fallback("开展灯2和展灯20", _room(), "operate", None, None, old) == prior


def test_comparison_preserves_other_routes_and_does_not_rerun_after_agreement():
    from home_named_lamp_power import compare_with_fallback

    def vote(*_):
        return ["turn_off", "preserve", "preserve", "preserve"], 49

    assert compare_with_fallback("关展灯2", _room(), "operate", "named/off", vote, pytest.fail) == {
        "action": "turn_off", "target": "灯0", "inference_ms": 49,
    }
    query = {"action": "read", "target": "灯0", "inference_ms": 81}
    assert compare_with_fallback("展灯2亮吗", _room(), "read", "named/on", pytest.fail, lambda: query) == query


@pytest.mark.parametrize("role", range(4))
@pytest.mark.parametrize("direction", ("on", "off"))
def test_registered_role_still_needs_named_scope_direction_and_all_members(role, direction):
    from home_named_lamp_power import compare_named_candidate

    room = _room()
    room["devices"][role]["demo_lamp"] = True
    raw = ("打开" if direction == "on" else "关掉") + "办公室演示灯"
    goals = ["preserve"] * 4
    goals[role] = "turn_" + direction

    def member(text, names):
        assert text == raw and names == list(NAMES)
        return iter(goals), 21

    target = room["devices"][role]["label"]
    def compare():
        return compare_named_candidate(raw, room, "operate", "named/" + direction, member, role_review=lambda: True)

    assert compare() == (
        {"target": target, "action": goals[role], "inference_ms": 21}, 21)
    goals[(role + 1) % 4] = goals[role]
    assert compare() == (None, 21)


@pytest.mark.parametrize("mark", ["none", "two", "offline", "no_state", "unknown", "other", "repeat", "label"])
def test_unresolved_roles_never_select_or_guess_a_lamp(mark):
    from home_named_lamp_power import compare_named_candidate

    room = _room()
    lamps = room["devices"]
    name = "办公室演示灯"
    if mark != "none":
        lamps[0]["demo_lamp"] = True
    if mark == "two":
        lamps[1]["demo_lamp"] = True
    if mark == "offline":
        lamps[0]["online"] = False
    if mark == "no_state":
        lamps[0]["state"] = {}
    if mark == "unknown":
        name = "一盏没登记的灯"
    if mark == "other":
        name += "和" + lamps[1]["label"]
    if mark == "repeat":
        name += "和" + name
    if mark == "label":
        name = lamps[0]["label"]
    assert compare_named_candidate("打开" + name, room, "operate", "named/on", pytest.fail,
                                   role_review=lambda: True) == (None, 0)


@pytest.mark.parametrize("purpose", ["hold", "read", "rule", "text", "undo_named"])
def test_role_never_selects_a_task(purpose):
    from home_named_lamp_power import compare_named_candidate

    room = _room()
    room["devices"][0]["demo_lamp"] = True
    assert compare_named_candidate("办公室演示灯", room, purpose, "named/on", pytest.fail,
                                   role_review=pytest.fail) == (None, 0)


@pytest.mark.parametrize("review", [None, lambda: False])
def test_unconfirmed_role_keeps_the_complete_selection(review):
    from home_named_lamp_power import compare_with_fallback

    room = _room()
    room["devices"][0]["demo_lamp"] = True
    answer = {"action": "clarify", "target": None, "inference_ms": 97}
    assert compare_with_fallback("打开办公室演示灯", room, "operate", "named/on", pytest.fail,
                                 lambda: answer, role_review=review) == answer
