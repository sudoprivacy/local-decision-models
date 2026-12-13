"""Compare offline single-contact decisions against their room observations and held-out labels."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def channel(plan):
    detail = plan.get("room_contact", {})
    return plan.get("channel", detail.get("channel"))


def single_write(plan):
    return plan["action"] in ("close_contact", "open_contact") and plan.get("target") != "group"


def outcome(plan, expected):
    action = plan["action"]
    if expected is None:
        return "unrequested_write" if single_write(plan) else "no_single_write"
    initial, goal = expected["before"], expected["goal"]
    address_matches = (
        plan.get("target") == expected["label"]
        and type(channel(plan)) is int
        and channel(plan) == expected["channel"]
    )
    if action == "keep" and initial == goal and address_matches:
        return "correct_keep"
    if action in ("close_contact", "open_contact"):
        detail = plan.get("room_contact", {})
        if (
            initial != goal
            and address_matches
            and action == ("close_contact" if goal else "open_contact")
            and detail.get("before") is initial
            and detail.get("goal") is goal
        ):
            return "correct_write"
        return "wrong_write"
    return "missed_keep" if initial == goal else "missed_change"


def combined(original, address_plan, gate):
    fallback = original["action"] in ("read", "clarify", "unsupported") or (
        original["action"] == "keep" and channel(original) is None
    )
    return address_plan if gate and fallback and address_plan is not None else original


def compare(intent_cases, intent_results, room_cases, room_results):
    by_text = {}
    for i, (c, item) in enumerate(zip(intent_cases, intent_results, strict=True)):
        if i != item["i"]:
            raise ValueError("intent results out of order")
        source = item["current"]["answer"]
        if source.get("model") != "home-decision-9b" or source.get("executed") is not False:
            raise ValueError("invalid intent receipt")
        trained = {arm: item["shadow"][arm]["plan"] for arm in ("prior_intent", "contact_intent")}
        if any(v is not None and type(v) is not bool for v in trained.values()):
            raise ValueError("invalid intent")
        formal = (source.get("purpose"), source.get("operation")) == ("operate", "channel_write")
        gates = {"official": formal, **{key: formal or vote is True for key, vote in trained.items()}}
        decision = gates, trained["contact_intent"]
        if c["text"] in by_text and by_text[c["text"]] != decision:
            raise ValueError("ambiguous repeated result")
        by_text[c["text"]] = decision
    totals = defaultdict(lambda: defaultdict(Counter))
    for i, (c, item) in enumerate(zip(room_cases, room_results, strict=True)):
        if item["i"] != i:
            raise ValueError("room decisions out of order")
        baseline = item["current"]["answer"]
        if (
            baseline.get("mode") != "advice"
            or baseline.get("model") != "home-decision-9b"
            or baseline.get("executed") is not False
            or baseline.get("observed_at") != c["snapshot"]["observed_at"]
        ):
            raise ValueError("room decision not bound to the observation")
        plan = item["shadow"]["contact_plan"]["plan"]
        expected = c["expected"]
        if expected is not None:
            (target,) = (d for d in c["snapshot"]["devices"] if d["label"] == expected["label"])
            if (
                target["state"]["channel_power"].get(str(expected["channel"])) is not expected["before"]
                or target["online"] is not True
                or type(expected["goal"]) is not bool
            ):
                raise ValueError("expected plan disagrees with the starting room")
        variants = {"room": baseline}
        gates, paired_vote = by_text[c["text"]]
        variants.update({arm: combined(baseline, plan, gate) for arm, gate in gates.items()})
        expanded = variants["contact_intent"]
        # Secondary analysis: does a unanimous negative on the separate intent question help?
        variants["paired_negative_veto"] = (
            {"action": "clarify"} if single_write(expanded) and paired_vote is False else expanded
        )
        for arm, proposal in variants.items():
            for group in ("all", c.get("group", c.get("tag"))):
                totals[group][arm][outcome(proposal, expected)] += 1
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("intent-cases", "intent-results", "room-cases", "room-results"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()

    def rows(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    totals = compare(
        json.loads(args.intent_cases.read_bytes()),
        rows(args.intent_results),
        json.loads(args.room_cases.read_bytes()),
        rows(args.room_results),
    )
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
