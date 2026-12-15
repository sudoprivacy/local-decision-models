from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_group_ballot import group_ballot, score_ballot


def room(names=("走廊灯1", "落地灯", "走廊灯2", "壁灯")):
    return {"devices": [
        {"label": str(i), "display_name": n, "product_type": 3, "online": i != 2}
        for i, n in enumerate(names)
    ] + [{"label": "门帘", "product_type": 6}]}


def test_ballot_keeps_raw_and_builds_all_choices_from_the_room_only():
    raw = "  只开走廊灯，其余不动。\n"
    questions = group_ballot(raw, room())
    assert len(questions) == 2
    other = group_ballot("哪一盏亮着？", room())
    for (state, prompt, options), (_, alt_prompt, alternatives) in zip(questions, other, strict=True):
        assert state["用户原话"] == raw
        assert state["本房间的灯"] == ["走廊灯1", "落地灯", "走廊灯2", "壁灯"]
        assert (prompt, options) == (alt_prompt, alternatives)
        assert None in options and len(options) <= 16
    scope = questions[1][2]
    assert ("全部走廊灯", ("0", "2")) in scope
    assert ("灯具保留：壁灯", ("0", "1", "2")) in scope
    assert ("全部灯具", ("0", "1", "2", "3")) in scope
    assert len({key[1] for key in scope if key}) == len(scope) - 1


@pytest.mark.parametrize("reverse", [True, False])
def test_binds_model_votes_by_registered_id_in_both_orders(reverse):
    snapshot = room()
    if reverse:
        snapshot["devices"].reverse()
    seen = []

    def choose(specs):
        seen.append(specs)
        chosen = next(key for key in specs[1][2] if key and key[0] == "灯具保留：落地灯")
        return iter(("turn_off", chosen)), 321

    advice, elapsed = score_ballot("原文", snapshot, choose)
    assert elapsed == 321 and len(seen) == 1
    assert advice["action"] == "turn_off" and advice["target"] == "group"
    assert advice["members"] == (["3", "2", "0"] if reverse else ["0", "2", "3"])


def test_model_decline_and_malformed_answers_never_produce_a_partial_plan():
    valid = ("全部走廊灯", ("0", "2"))
    for votes in [(None, valid), ("turn_on", None), (None, None)]:
        assert score_ballot("原文", room(), lambda _: (votes, 12)) == (None, 12)
    for votes in [("turn_off", ("全部走廊灯", ("0",))), ("invert", valid), ("turn_on",), (None, None, None)]:
        with pytest.raises(ValueError):
            score_ballot("原文", room(), lambda _: (votes, 12))


def test_no_partial_ballot_on_an_ambiguous_or_oversized_inventory():
    ambiguous = room()
    ambiguous["devices"][2]["label"] = "0"
    for snapshot in (room([]), room(["a"]), room(["a", "a"]), ambiguous,
                     room([f"fixture{i}" for i in range(14)])):
        assert score_ballot("原文", snapshot, lambda _: pytest.fail("unexpected score")) == (None, 0)


def ready():
    data = room()
    data["observed_at"] = "2026-12-15T10:00:00+00:00"
    for r in data["devices"]:
        r.update(online=True, state={"power": False} if r["product_type"] == 3 else {"position_percent": 0})
    return data


def receipt(frame):
    return dict(schema="residential.room.group_power_plan.v1", model="home-decision-9b", mode="advice",
                executed=False, observed_at=frame["observed_at"], inference_ms=13, scope="immediate",
                goals={"0": "on", "1": "keep", "2": "on", "3": "keep"})


@pytest.mark.parametrize("primary", ["turn_on", None])
def test_scope_and_verified_power_must_name_the_same_complete_inventory(primary):
    from home_group_ballot import checked_group

    raw = "  原始指令  "
    calls = []
    def choose(specs):
        calls.append(specs)
        if len(calls) == 1:
            return iter([primary, ("全部走廊灯", ("0", "2"))]), 3
        return iter([("走廊灯1", "走廊灯2"), ()]), 4

    def verify(text, frame):
        assert text == raw
        assert [r["label"] for r in frame["lamps"]] == list("0123")
        return receipt(frame)

    result, elapsed = checked_group(raw, ready(), choose, verify)
    assert result == {"action": "turn_on", "target": "group", "group": "全部走廊灯", "members": ["0", "2"]}
    assert elapsed == (16 if primary else 20)
    assert len(calls) == (1 if primary else 2)


@pytest.mark.parametrize("other", [
    {"0": "on", "2": "on"},
    {"0": "on", "1": "off", "2": "on", "3": "keep"},
    {"0": "off", "1": "keep", "2": "off", "3": "keep"},
    {},
])
def test_disagreement_cannot_fast_track_the_group(other):
    from home_group_ballot import checked_group

    def choose(_):
        return ("turn_on", ("全部走廊灯", ("0", "2"))), 3

    assert checked_group("原文", ready(), choose, lambda _, f: {**receipt(f), "goals": other}) == (None, 16)
    with pytest.raises(ValueError, match="Mismatched"):
        checked_group("原文", ready(), choose, lambda _, f: {**receipt(f), "observed_at": "other"})
    blocked = ready()
    blocked["devices"][2]["online"] = False
    assert checked_group("原文", blocked, choose, lambda *_: pytest.fail("offline member")) == (None, 3)


def test_group_ballot_only_runs_on_model_selected_immediate_operation(monkeypatch):
    import home_room_request_purpose as route

    data = ready()
    data["devices"].pop()
    def choose(_):
        return ("turn_on", ("全部走廊灯", ("0", "2"))), 3

    def forbidden(*a, **kw):
        pytest.fail("unexpected model call")

    monkeypatch.setattr(route, "select_room_action", forbidden)
    for purpose in ("hold", "rule", "text", "operate"):
        result = route.select_purpose_action(
            "保留原话", data, [], None, forbidden, choose_purpose=lambda *_: (purpose, 2),
            catalog_power_batch=choose if purpose == "operate" else forbidden,
            independent_group_review=lambda _, f: receipt(f),
        )
        expected = {"hold": "hold", "rule": "future_rule", "text": "text_request", "operate": "turn_on"}
        assert result["action"] == expected[purpose]
        assert result["inference_ms"] == (18 if purpose == "operate" else 2)


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("uniform", [None, "turn_on"])
def test_mixed_goals_follow_registered_identity_and_need_two_agreeing_answers(backwards, uniform):
    from home_group_ballot import checked_group
    from home_lamp_relation import subset_key

    snapshot = ready()
    if backwards:
        snapshot["devices"].reverse()
    raw = "  打开走廊灯1，关闭走廊灯2，其他不要动。\n"
    inventory = {r["label"]: r["display_name"] for r in snapshot["devices"] if r["product_type"] == 3}
    goals = {"0": "on", "1": "keep", "2": "off", "3": "keep"}
    calls = []

    def choose(specs):
        calls.append(specs)
        for state, _, _ in specs:
            assert raw in state.values()
        if len(calls) == 1:
            return (uniform, None), 5
        return iter([("走廊灯1",), ("走廊灯2",)]), 7

    def review(text, frame):
        assert text == raw and [r["label"] for r in frame["lamps"]] == list(inventory)
        return {**receipt(frame), "goals": goals}

    result, elapsed = checked_group(raw, snapshot, choose, review, mixed_power=True)
    assert elapsed == 25 and len(calls) == 2
    assert result == dict(target="group", action="set_member_power", goals=goals,
                          group=subset_key(inventory, {"0", "2"}),
                          members=["2", "0"] if backwards else ["0", "2"])


@pytest.mark.parametrize("case", ["reversed", "offline", "overlap", "invalid", "incomplete"])
def test_conflicting_mixed_choices_hold_before_a_partial_fallback(case):
    from home_group_ballot import checked_group

    snapshot = ready()
    goals = {"0": "on", "1": "keep", "2": "off", "3": "keep"}
    if case == "offline":
        snapshot["devices"][2]["online"] = False
    if case == "invalid":
        goals["1"] = "other"
    answers = iter([("turn_on", ("全部走廊灯", ("0", "2"))),
                    (("走廊灯2",) if case == "reversed" else ("走廊灯1",),
                     () if case == "incomplete" else ("走廊灯1",))])
    result, _ = checked_group("原文", snapshot, lambda _: (next(answers), 2),
                              lambda _, f: {**receipt(f), "goals": goals}, mixed_power=True)
    assert result == {"action": "clarify", "target": "clarify"}


def test_mixed_complete_group_and_oversized_catalog_use_exact_named_roles():
    from home_group_ballot import mixed_proposal, mixed_vote

    lamps = ready()["devices"][:2]
    plan, _ = mixed_proposal("原文", lamps, ("off", "on"),
                             lambda _: (iter([("落地灯",), ("走廊灯1",)]), 8))
    assert plan["group"] == "全部灯具" and plan["members"] == ["0", "1"]
    names = ["吊灯1", "吊灯2", "床头灯", "过道灯", "装饰灯", "台灯"]

    def family(specs):
        assert all(state["用户原话"] == " 原文 " and len(options) <= 16 for state, _, options in specs)
        return (("吊灯1", "吊灯2"), ("台灯",)), 10

    assert mixed_vote(" 原文 ", names, family) == (("on", "on", "keep", "keep", "keep", "off"), 10)
    assert mixed_vote(" 原文 ", names, lambda _: ((("吊灯1", "吊灯2"), ("吊灯1",)), 7)) == ((), 7)


def test_mixed_group_is_opt_in_and_cannot_turn_an_explanation_into_a_command(monkeypatch):
    from home_group_ballot import checked_group
    import home_room_request_purpose as route

    def forbidden(*args, **kwargs):
        pytest.fail("do not score members")

    assert checked_group("原文", ready(), lambda _: ((None, None), 5), forbidden) == (None, 5)
    monkeypatch.setattr(route, "select_room_action", forbidden)
    for purpose in ("hold", "rule", "text"):
        result = route.select_purpose_action(
            "原文", ready(), [], None, forbidden, choose_purpose=lambda *_: (purpose, 2),
            catalog_power_batch=forbidden, independent_group_review=forbidden, mixed_power=True,
        )
        assert result["action"] in ("hold", "future_rule", "text_request")
