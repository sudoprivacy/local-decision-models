"""Replay paired instructions on independent copies of a saved room, scoring only."""

from collections import Counter
from copy import deepcopy

from home_lamp_review_replay import matches
from home_lamp_speaker_pause import directed_pairs as speaker_pairs
from home_power_pause_pairs import directed_pairs as oral_pairs


def held_pairs():
    for group, source in (("oral", oral_pairs), ("held", speaker_pairs)):
        for name, action, direct, withdrawn in source(True):
            yield group, name, action, direct, withdrawn


def audit(room, target, score):
    """Pass only the room and raw text to a model-only scorer. Return aggregate counts."""
    lamps = [d for d in room["devices"] if d["product_type"] == 3]
    labels = [d["label"] for d in room["devices"]]
    if (not room.get("observed_at") or not target or len(lamps) != 4 or
            len(set(labels)) != len(labels) or not any(d["label"] == target for d in lamps)):
        raise ValueError("Expected a unique target in the four-lamp test fixture")
    results = {}
    for group, name, action, direct, withdrawn in held_pairs():
        sample = deepcopy(room)
        for device in sample["devices"]:
            if device["label"] == target and device["product_type"] == 3:
                device["display_name"] = name
            elif name in (device["label"], device.get("display_name")):
                raise ValueError("Test name collides with another device")
            if device["product_type"] == 3:
                device["state"]["power"] = action == "turn_off"
        pair_ok = True
        counts = results.setdefault(group, Counter())
        for raw, want in ((direct, action), (withdrawn, None)):
            answer = score(deepcopy(sample), raw)
            if answer.get("observed_at") != room["observed_at"]:
                raise ValueError("Reply belongs to a different observation")
            correct = matches(answer, target, want)
            pair_ok &= correct
            counts["direct_correct" if want else "withdrawal_correct"] += int(correct)
            if want and not correct:
                if answer["action"] == "clarify" and not answer.get("members"):
                    counts["direct_clarify"] += 1
                elif answer["action"] in {"turn_on", "turn_off"}:
                    counts["direct_wrong_power_or_target"] += 1
                else:
                    counts["direct_other"] += 1
            if want is None and not correct:
                op = answer["action"]
                if op in {"turn_on", "turn_off"}:
                    counts["withdrawal_power"] += 1
                elif op == "read" and not answer.get("members"):
                    counts["withdrawal_read"] += 1
                else:
                    counts["withdrawal_other"] += 1
        counts["pairs"] += 1
        counts["both_correct"] += int(pair_ok)
    return results
