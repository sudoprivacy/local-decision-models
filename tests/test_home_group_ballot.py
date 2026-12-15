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


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("variant,accepted", [
    ("agrees", True), ("declined", False), ("opposite", False), ("missing", False),
    ("extra", False), ("partial", False), ("other_direction", False),
])
def test_fallback_group_needs_exact_independent_agreement(monkeypatch, mixed, variant, accepted):
    import home_room_request_purpose as route

    data = ready()
    data["devices"].pop()
    original = "  原话保持不变。\n"
    seen = []

    def review(raw, frame):
        assert raw == original
        seen.append(frame)
        result = receipt(frame)
        if variant == "declined":
            result.update(scope="unverified", goals={})
        elif variant == "opposite":
            result["goals"].update({"0": "off", "2": "off"})
        elif variant == "missing":
            result["goals"]["1"] = "on"
        elif variant == "extra":
            result["goals"]["2"] = "keep"
        elif variant == "partial":
            result["goals"].pop("3")
        return result

    plan = {"target": "group", "action": "turn_off" if variant == "other_direction" else "turn_on",
            "members": ["2", "0"], "group": "全部走廊灯", "inference_ms": 7}
    monkeypatch.setattr(route, "select_room_action", lambda *args, **kwargs: plan)
    result = route.select_purpose_action(
        original, data, [], None, lambda *_: ("operate", 2), catalog_power_batch=lambda _: ((None, None), 3),
        independent_group_review=review, mixed_power=mixed,
    )
    assert len(seen) == 1
    assert result["inference_ms"] == 2 + 3 + 7 + 13
    if accepted:
        assert result == {**plan, "inference_ms": 25}
    else:
        assert result == {"target": "clarify", "action": "clarify", "inference_ms": 25}


def test_declined_group_cannot_revive_through_catalog_or_change_an_unrelated_action(monkeypatch):
    import home_room_request_purpose as route
    import home_lamp_catalog_power as catalog

    data = ready()
    data["devices"].pop()
    seen = []
    def review(raw, frame):
        seen.append(raw)
        return {**receipt(frame), "scope": "unverified", "goals": {}}

    def choose(specs):
        return ("turn_off", ("全部灯具", ("0", "1", "2", "3"))), 3

    def run():
        return route.select_purpose_action(
            "原文", data, [], None, lambda *_: ("operate", 2), catalog_power_batch=choose,
            independent_group_review=review,
        )

    monkeypatch.setattr(route, "select_room_action",
                        lambda *args, **kwargs: {"target": "clarify", "action": "clarify", "inference_ms": 7})
    recovered = dict(target="group", action="turn_off", group="全部灯具", members=["0", "1", "2", "3"])
    monkeypatch.setattr(catalog, "recover_power_group", lambda *a, **k: (recovered, 11))
    assert run() == {"target": "clarify", "action": "clarify", "inference_ms": 36}
    assert seen == ["原文"]
    panel = dict(target="group", action="open_contact", members=["a", "b"], inference_ms=7)
    monkeypatch.setattr(route, "select_room_action", lambda *a, **k: panel)
    assert run() == {**panel, "inference_ms": 25}
    assert seen == ["原文", "原文"]


@pytest.mark.parametrize("members", [["0", "2"], ["0", "0"], ["0", "9"], ["0"], [], None])
def test_invalid_or_offline_group_does_not_call_reviewer(members):
    from home_group_ballot import GroupPowerReview

    data = ready()
    data["devices"][2]["online"] = False
    gate = GroupPowerReview("原文", data, lambda *_: pytest.fail("invalid group"))
    proposal = dict(target="group", action="turn_on", members=members, inference_ms=5)
    assert gate.check_fallback(proposal) == {"target":"clarify", "action":"clarify", "inference_ms":5}


@pytest.mark.parametrize("action,target", [("keep", "0"), ("unsupported", "unsupported")])
@pytest.mark.parametrize("result", ["matches", "reverse", "incomplete", "overlap", "effect_reversed", "offline"])
def test_group_recovery_requires_complete_directions_before_effect(monkeypatch, action, target, result):
    import home_room_request_purpose as route

    room = ready()
    if result == "offline":
        room["devices"][2]["online"] = False
    monkeypatch.setattr(route, "select_room_action", lambda *_a, **_kw: dict(
        target=target, action=action, inference_ms=10, unrelated=True,
    ))
    raw = "  点亮两个展位的照明，别动其他灯。\n"
    calls = []

    def batch(specs):
        calls.append(specs)
        assert all(raw in q[0].values() for q in specs)
        if len(calls) == 1:
            return (None, None), 3
        if len(calls) == 2:
            on = ("走廊灯1", "走廊灯2")
            assert len(specs) == 2 and all(on in q[2] for q in specs)
            return {"reverse": ((), on), "incomplete": (("走廊灯1",), ()), "overlap": (on, on)}.get(
                result, (on, ())), 5
        assert len(calls) == 3 and len(specs) == 1 and "turn_on" in specs[0][2]
        return ("turn_off" if result == "effect_reversed" else "turn_on",), 7

    reviews = []
    def review(msg, frame):
        reviews.append(msg)
        return receipt(frame)

    final = route.select_purpose_action(
        raw, room, [], None, lambda *_: ("operate", 2), catalog_power_batch=batch, complete_group_power=True,
        review_group_effect=True, independent_group_review=review, mixed_power=True,
    )
    assert reviews == [raw] and "unrelated" not in final
    assert len(calls) == (3 if result in ("matches", "effect_reversed") else 2)
    assert final["inference_ms"] == (40 if len(calls) == 3 else 33)
    if result == "matches":
        assert (final["target"], final["action"], final["members"]) == ("group", "turn_on", ["0", "2"])
    else:
        assert final["action"] == "clarify" and "members" not in final


@pytest.mark.parametrize("target,action,scope,verified,expected", [
    ("0", "read", True, False, "clarify"),
    ("0", "read", False, False, "read"),
    ("0", "read", False, True, "clarify"),
    ("0", "turn_on", False, True, "clarify"),
    ("0", "turn_off", False, True, "clarify"),
    ("门帘", "read", True, True, "read"),
    ("门帘", "unsupported", True, True, "unsupported"),
    ("0", "brighten", False, True, "brighten"),
])
def test_multi_lamp_disagreement_does_not_execute_one_member_or_mask_as_a_read(
    monkeypatch, target, action, scope, verified, expected,
):
    import home_room_request_purpose as route

    selection = ("全部走廊灯", ("0", "2")) if scope else None
    monkeypatch.setattr(route, "select_room_action", lambda *_a, **_kw: dict(
        target=target, action=action, inference_ms=8,
    ))
    def review(_, frame):
        return receipt(frame) if verified else {**receipt(frame), "scope": "unverified", "goals": {}}

    answer = route.select_purpose_action(
        "  原始请求 ", ready(), [], None, lambda *_: ("operate", 2), mixed_power=True,
        catalog_power_batch=lambda _: (("turn_off", selection), 5), independent_group_review=review,
    )
    assert answer["action"] == expected
    assert answer["inference_ms"] == 28


@pytest.mark.parametrize("scope", [None, ("全部走廊灯", ("0", "2"))])
@pytest.mark.parametrize("target,action", [
    ("门帘", "position"), ("3", "turn_on"), ("0", "read"), ("0", "brighten"), ("group", "turn_on")
])
@pytest.mark.parametrize("goals", [{}, {"0": "keep", "1": "keep", "2": "keep", "3": "on"}])
def test_deferred_ballot_only_revisits_scope_for_a_lamp_read(monkeypatch, scope, target, action, goals):
    import home_room_request_purpose as route

    raw = "  把窗帘移到50%\n" if action == "position" else "  保留原话。\n"
    data = ready()
    data["devices"][-1]["state"].update(travel_calibrated=True, target_position_percent=0)
    plan = dict(target=target, action=action, inference_ms=7)
    if target == "group":
        plan.update(group="全部走廊灯", members=["0", "2"])
    monkeypatch.setattr(route, "select_room_action", lambda *a, **kw: dict(plan))

    def run(defer):
        calls = []
        def batch(specs):
            assert specs == group_ballot(raw, ready())
            calls.append("ballot")
            return ("turn_on", scope), 3

        def review(text, frame):
            assert text == raw
            calls.append("review")
            return {**receipt(frame), "goals": goals}

        answers = iter(["operate", 0, "move", "move"] if action == "position" else ["operate"])
        result = route.select_purpose_action(
            raw, data, [], None, lambda *_: (next(answers), 2), catalog_power_batch=batch,
            independent_group_review=review, mixed_power=True, defer_uniform_ballot=defer,
        )
        assert list(answers) == []
        if action == "position":
            assert result["curtain_position"] == {"before": 0, "goal": 50}
        return result, calls

    old, before = run(False)
    new, after = run(True)
    assert before == ["ballot", "review"]
    if action == "read":
        assert after == ["review", "ballot"]
        assert new == old
        assert new["action"] == ("clarify" if scope else "read")
    else:
        assert after == ["review"]
        assert new == {**old, "inference_ms": old["inference_ms"] - 3}
        assert new["action"] == ("clarify" if target == "group" else action)


@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("disagree", [True, False])
def test_deferred_ballot_never_promotes_a_lone_prediction(mixed, disagree):
    from home_group_ballot import GroupPowerReview

    calls = []
    def review(raw, frame):
        calls.append("review")
        ans = receipt(frame)
        if mixed:
            ans["goals"]["2"] = "off"
        return ans

    def batch(specs):
        if mixed:
            assert specs != group_ballot("原文", ready())
            calls.append("sets")
            return (("走廊灯1",), ("壁灯" if disagree else "走廊灯2",)), 5
        assert specs == group_ballot("原文", ready())
        calls.append("ballot")
        return ("turn_off" if disagree else "turn_on", ("全部走廊灯", ("0", "2"))), 5

    gate = GroupPowerReview("原文", ready(), review)
    result, cost = gate.propose(batch, mixed_power=True, defer_uniform_ballot=True)
    assert calls == ["review", "sets" if mixed else "ballot"]
    assert cost == 18
    if disagree:
        assert result == ({"action": "clarify", "target": "clarify"} if mixed else None)
    else:
        assert result["members"] == ["0", "2"]
        assert result["action"] == ("set_member_power" if mixed else "turn_on")


def test_deferred_and_eager_group_votes_agree_on_every_four_lamp_assignment():
    from itertools import product
    from home_group_ballot import GroupPowerReview

    data = ready()
    raw = "  保持原话。\n"
    # Four distinct families give all 15 nonempty subsets a catalog slot.
    data["devices"][0]["display_name"] = "吊灯"
    data["devices"][2]["display_name"] = "走廊灯"
    ballot = group_ballot(raw, data)
    labels = [r["label"] for r in data["devices"] if r["product_type"] == 3]
    names = [r["display_name"] for r in data["devices"] if r["product_type"] == 3]
    for positions in product(("keep", "on", "off"), repeat=len(labels)):
        goals = dict(zip(labels, positions, strict=True))
        sets = [tuple(sorted(n for n, v in zip(names, positions, strict=True) if v == goal))
                for goal in ("on", "off")]

        def review(text, frame):
            assert text == raw
            return {**receipt(frame), "goals": goals}

        for direction, scope in product(ballot[0][2], ballot[1][2]):
            def batch(specs):
                if specs == ballot:
                    return (direction, scope), 3
                assert len(specs) == 2
                assert all(v in spec[2] for v, spec in zip(sets, specs, strict=True))
                return sets, 5

            eager, lazy = (GroupPowerReview(raw, data, review) for _ in range(2))
            before, baseline = eager.propose(batch, mixed_power=True)
            after, elapsed = lazy.propose(batch, mixed_power=True, defer_uniform_ballot=True)
            assert after == before, (positions, direction, scope)
            assert elapsed <= baseline
            if before is None:
                read = {"target": labels[0], "action": "read"}
                original, cost = eager.fallback_conflict(read, batch)
                delayed, extra = lazy.fallback_conflict(read, batch)
                assert delayed == original
                # An unresolved direction formerly also scored explicit on/off
                # sets. Only the scope matters for a subsequent lamp read.
                skipped_sets = (direction is None and scope is not None
                                and sum(p != "keep" for p in positions) < 2)
                assert elapsed + extra == baseline + cost - (5 if skipped_sets else 0)


@pytest.mark.parametrize("positions", [{}, {"0": "on", "1": "keep", "2": "keep", "3": "keep"},
                                       {"0": "keep", "1": "keep", "2": "keep", "3": "keep"}])
@pytest.mark.parametrize("defer", [True, False])
def test_unavailable_group_recovery_keeps_the_room_selected_lamp_for_property_review(
    monkeypatch, positions, defer,
):
    import home_room_request_purpose as route

    raw = "  打开走廊灯1，并将它的色温设置为3900 K。\n"
    snapshot = ready()
    plan = dict(target="0", action="clarify", inference_ms=7)

    def selected(text, room, *args, **kwargs):
        assert text == raw and room is snapshot
        return dict(plan)

    monkeypatch.setattr(route, "select_room_action", selected)
    def review(text, frame):
        assert text == raw
        return {**receipt(frame), "goals": positions}

    calls = []
    def batch(specs):
        # Any later group search could only supply a conflicting power plan.
        assert not defer and specs == group_ballot(raw, snapshot)
        calls.append(specs)
        return ("turn_on", ("全部走廊灯", ("0", "2"))), 3

    answer = route.select_purpose_action(
        raw, snapshot, [], None, lambda *_: ("operate", 2), catalog_power_batch=batch,
        complete_group_power=True, review_group_effect=True, independent_group_review=review,
        mixed_power=True, defer_uniform_ballot=defer, model_kelvin=True,
    )
    assert len(calls) == int(not defer)
    assert answer == {**plan, "inference_ms": 22 if defer else 25}


def test_group_search_still_checks_scope_direction_and_all_positions_for_a_real_group(monkeypatch):
    import home_room_request_purpose as route

    data = ready()
    monkeypatch.setattr(route, "select_room_action", lambda *a, **kw: dict(
        target="0", action="clarify", inference_ms=7,
    ))
    for selected, expected in [(("走廊灯1", "走廊灯2"), "turn_on"), (("走廊灯1", "落地灯"), "clarify")]:
        votes = iter([((None, None), 3), ((tuple(sorted(selected)), ()), 5), (("turn_on",), 11)])
        result = route.select_purpose_action(
            "请把两盏走廊灯打开。", data, [], None, lambda *_: ("operate", 2),
            catalog_power_batch=lambda _: next(votes), complete_group_power=True,
            review_group_effect=True, independent_group_review=lambda t, f: receipt(f),
            mixed_power=True, defer_uniform_ballot=True,
        )
        assert not list(votes)
        assert result["action"] == expected
        assert result.get("members") == (["0", "2"] if expected == "turn_on" else None)
        assert result["inference_ms"] == 41


@pytest.mark.parametrize("effects,expected", [
    (["turn_on", "turn_on"], "turn_on"),
    (["turn_on", None], "clarify"),
    ([None, "turn_on"], "clarify"),
    (["turn_on", "turn_off"], "clarify"),
    (["turn_off", "turn_off"], "clarify"),
    ([None, None], "clarify"),
    (["turn_on"], "error"),
    (["turn_on", "invalid"], "error"),
    (["turn_on", "turn_on", "turn_on"], "error"),
])
def test_named_group_direction_checks_preserved_lamps_and_never_overrules_independent_goals(
    monkeypatch, effects, expected,
):
    import home_room_request_purpose as route

    raw = "  只打开两盏走廊灯，其他灯别动。\n"
    data = ready()
    plan = dict(target="group", group="全部走廊灯", action="turn_on", members=["0", "2"], inference_ms=7)
    monkeypatch.setattr(route, "select_room_action", lambda *a, **kw: dict(plan))
    seen = []
    def batch(specs):
        if not seen:
            seen.append("initial")
            assert specs == group_ballot(raw, data)
            return (None, None), 3
        seen.append("effects")
        assert len(specs) == 2
        for step, (state, _, choices) in zip([1, -1], specs, strict=True):
            assert state["员工完整原话"] == raw
            assert state["待核对的整组灯"] == ["走廊灯1", "走廊灯2"][::step]
            assert state["其他灯"] == ["落地灯", "壁灯"][::step]
            for action in ("turn_on", "turn_off"):
                assert "、".join(state["待核对的整组灯"]) in choices[action]
                assert "、".join(state["其他灯"]) in choices[action]
            assert None in choices
        return iter(effects), 11

    def run():
        return route.select_purpose_action(
            raw, data, [], None, lambda *_: ("operate", 2), catalog_power_batch=batch,
            review_group_effect=True, independent_group_review=lambda t, f: receipt(f),
            mixed_power=True, defer_uniform_ballot=True, named_group_effects=True,
        )

    if expected == "error":
        with pytest.raises(ValueError, match="Unrecognized group power effect"):
            run()
    else:
        result = run()
        assert result["inference_ms"] == 36
        assert result["action"] == expected
        if expected == "turn_on":
            assert result == {**plan, "inference_ms": 36}
        else:
            assert result == {"target": "clarify", "action": "clarify", "inference_ms": 36}
    assert seen == ["initial", "effects"]
