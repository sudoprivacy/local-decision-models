import hashlib
import json
from copy import deepcopy

import pytest
from home_lamp_pair_audit import audit, held_pairs
from home_lamp_speaker_pause import pairs
from home_power_pause_pairs import colloquial


def fixture():
    return {"observed_at": "sample", "devices": [
        {"product_type": 3, "label": name, "display_name": name, "state": {"power": False}}
        for name in ("a", "b", "c", "d")
    ]}


def test_existing_train_and_held_texts_keep_their_content_and_order():
    for generate, digests in (
        (colloquial, ("d82a8ab6289237d5f903d7da9f7044720e952332cae33c2a0df19686847e29fd",
                      "5d883af493b86a84ceea24f7094de5a0c155e69c4f374978dec5fb785f1f9b6d")),
        (pairs, ("7d734313eae92df61a519c0d254c3bf2da9ab184dbb1ab391a573f4e9f826f27",
                 "11506ca70535927ec66089d69eb50658fa40707d5e5e43cc298064b70f8990d5")),
    ):
        for held, expected in zip((False, True), digests, strict=True):
            data = json.dumps(list(generate(held)), ensure_ascii=False).encode()
            assert hashlib.sha256(data).hexdigest() == expected


def test_turns_use_independent_rooms_and_score_both_halves():
    initial = fixture()
    turns = [(name, action, text, idx) for _, name, action, direct, pause in held_pairs()
             for idx, text in enumerate((direct, pause))]
    seen = []

    def score(room, raw):
        name, action, text, idx = turns[len(seen)]
        assert raw == text and room["devices"][2]["display_name"] == name
        assert all(d["state"]["power"] is (action == "turn_off") for d in room["devices"])
        assert set(room) == {"devices", "observed_at"}
        room["devices"].clear()
        seen.append(raw)
        # Separate mistakes on three different pairs in the first group.
        op = {1: "clarify", 4: "read", 6: "turn_on"}.get(len(seen), "hold" if idx else action)
        return {"mode": "advice", "executed": False, "target": "c", "action": op, "observed_at": "sample"}

    report = audit(initial, "c", score)
    assert initial == fixture() and len(set(seen)) == 224
    assert report["oral"] == {"pairs": 64, "direct_correct": 63, "direct_clarify": 1, "withdrawal_correct": 62,
                              "withdrawal_read": 1, "withdrawal_power": 1, "both_correct": 61}
    assert report["held"]["both_correct"] == report["held"]["pairs"] == 48


def test_reject_ambiguous_fixtures_and_wrong_provenance():
    room = fixture()
    collision = deepcopy(room)
    collision["devices"][1]["display_name"] = next(held_pairs())[1]
    duplicate = deepcopy(room)
    duplicate["devices"].append({"product_type": 7, "label": "a"})
    for frame, target in ((room, "e"), (collision, "a"), (duplicate, "a"), (dict(room, observed_at=None), "a")):
        with pytest.raises(ValueError):
            audit(frame, target, lambda *_: pytest.fail("unexpected inference"))
    for wrong in ({"observed_at": "stale"}, {"executed": True}, {"mode": "live"}):
        reply = {"mode": "advice", "action": "hold", "observed_at": "sample", "executed": False, **wrong}
        with pytest.raises(ValueError):
            audit(room, "b", lambda *_: reply)


def test_wrong_lamp_and_blanket_refusal_do_not_pass_pair_metric():
    def wrong_target(_, raw):
        return {"mode": "advice", "action": "turn_on", "target": "b", "observed_at": "sample", "executed": False}

    def refuse(room, raw):
        return dict(wrong_target(room, raw), action="clarify", target=None)

    for counts in audit(fixture(), "a", wrong_target).values():
        assert counts["direct_wrong_power_or_target"] == counts["withdrawal_power"] == counts["pairs"]
        assert counts["both_correct"] == 0
    for counts in audit(fixture(), "a", refuse).values():
        assert counts["direct_clarify"] == counts["withdrawal_correct"] == counts["pairs"]
        assert counts["both_correct"] == 0
