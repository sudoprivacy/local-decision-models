"""Exercise the model-only immediate group checks with synthetic votes."""
import pytest

from home_room_selection import group_power_questions, select_power_group, verify_single_lamp_scope


RAW = "  保留一盏，调整另外两盏。  "
ROOM = {"devices": [{"label": label, "display_name": name, "product_type": 3}
                    for label, name in zip("ABC", ("壁灯1", "壁灯2", "门灯"), strict=True)]}


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected later-stage vote")


def group(batch, members=forbidden, verify=forbidden):
    return select_power_group(RAW, ROOM, verify, member_batch=members, use_member_direction=True,
                              group_intent_batch=batch, direction_pair=forbidden)


def test_blind_check_uses_words_without_suggesting_the_power_goal():
    category, intent, direction = group_power_questions(RAW)
    for state, _, _ in (category, intent, direction):
        assert state == {"员工原话": RAW}
    assert set(intent[2]) == {"yes", "no"}
    assert set(direction[2]) == {"turn_on", "turn_off", "unclear"}


@pytest.mark.parametrize(("votes", "expected"), [
    (["other"], "clarify"), (["lamp", "no"], "hold"), (["lamp", "yes", "unclear"], "clarify"),
])
def test_unrequested_action_never_uses_members_or_forces_unused_direction(votes, expected):
    def batch(specs):
        assert specs == group_power_questions(RAW)
        def stream():
            yield from votes
            pytest.fail("Unneeded direction consumed")
        return stream(), 9
    answer = group(batch)
    assert answer["action"] == expected and answer["inference_ms"] == 9
    assert not answer.get("members")


@pytest.mark.parametrize("vote", [["lamp", "unknown"], ["lamp", "yes", "wrong"]])
def test_invalid_intent_and_direction_cannot_authorize_an_action(vote):
    with pytest.raises(ValueError):
        group(lambda _: (iter(vote), 8))


@pytest.mark.parametrize("direction", ["turn_on", "turn_off"])
@pytest.mark.parametrize("exact", [False, True])
def test_group_carries_the_direction_to_member_review_and_still_checks_partition(direction, exact):
    def members(text, names, **kwargs):
        assert text == RAW and names == ["壁灯1", "壁灯2", "门灯"]
        assert kwargs["direction"]() == direction
        return [direction, direction, "preserve"], 7

    def verify(state, question, choices):
        assert state["员工原话"] == RAW and state["将被操作的全部设备"] == ["壁灯1", "壁灯2"]
        assert state["其余会保持原状的灯"] == ["门灯"]
        return ("exact" if exact else "different"), 3

    result = group(lambda _: (iter(["lamp", "yes", direction]), 8), members, verify)
    assert result["action"] == (direction if exact else "clarify")
    assert result.get("members") == (["A", "B"] if exact else None)
    assert result["inference_ms"] == 18


def test_contradictory_member_direction_fails_before_partition_review():
    result = group(lambda _: (iter(["lamp", "yes", "turn_on"]), 8),
                   lambda *a, **kw: (["turn_off", "turn_off", "preserve"], 7))
    assert result["action"] == "clarify" and result["inference_ms"] == 15


def test_checked_single_lamp_does_not_expand_past_the_original_target():
    result = verify_single_lamp_scope(RAW, ROOM, forbidden, lambda *_: (["turn_on"] * 3, 9),
                                      "A", "turn_on", 2, allow_widening=False)
    assert result == {"target": "clarify", "action": "clarify", "inference_ms": 11}


def test_unsupported_member_configuration_fails_closed():
    with pytest.raises(ValueError):
        select_power_group(RAW, ROOM, forbidden, group_intent_batch=forbidden)


@pytest.mark.parametrize(("intent", "expected"), [("no", "hold"), ("yes", "turn_off")])
def test_unmodified_words_flow_through_purpose_and_every_group_review(intent, expected):
    from home_room_request_purpose import select_purpose_action

    room = {"observed_at": "2026-12-10T07:00:00Z",
            "devices": [dict(d, online=True, state={"power": True}) for d in ROOM["devices"]]}
    seen = []

    def choose(state, question, options):
        assert RAW in state.values()
        if "operate" in options:
            return "operate", 10
        if True in options:
            return True, 11
        assert intent == "yes" and "exact" in options
        return "exact", 12

    def triple(questions):
        assert questions == group_power_questions(RAW)
        seen.append(questions)
        return iter(["lamp", intent, "turn_off"]), 7

    def members(text, names, *, direction):
        assert intent == "yes" and text == RAW and names == ["壁灯1", "壁灯2", "门灯"]
        return [direction()] * 2 + ["preserve"], 8

    answer = select_purpose_action(RAW, room, [], None, choose, ground_panel=True,
                                   member_batch=members, use_member_direction=True,
                                   direction_pair=forbidden, group_intent_batch=triple)
    assert len(seen) == 1
    assert answer["action"] == expected and answer["inference_ms"] == (48 if intent == "yes" else 28)
    assert answer.get("members") == (["A", "B"] if intent == "yes" else None)
