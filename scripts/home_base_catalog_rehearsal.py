"""Replay one private pair against all four initial power combinations.

No answer key is used. All IDs, states and addresses are generated locally.
Only lamps are simulated. The entire catalog still binds the archived request.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from itertools import product

from home_base_catalog_pair import _opinions
from home_base_lamp_rehearsal import _cycle, _frame, _LampFixture, _read, _trial_rows
from home_base_pair_methods import VERSIONS, reviewer
from home_base_pair_verdict import room_pair

from ldm.contracts import DomainError


def _expected(initial, goals):
    # Check the observed frame independently from the proposal-to-packet code.
    desired = deepcopy(initial)
    if goals is None:
        return desired, "withheld"
    for name, step in goals.items():
        op = step["op"]
        if op == "bright":
            if not initial[name][0]:
                return initial, "level_requires_power"
            desired[name][1] = step["value"]
        elif op == "on" or op == "off":
            desired[name][0] = op == "on"
        elif op != "preserve":
            raise ValueError("unexpected_mock_operation")
    return desired, "already_at_goal" if desired == initial else "mock_changed"


def rehearse_pair(room, text, proposal, review, *, version, registered_rooms=(), counted=False):
    """Use a fresh loopback fixture per state. Never return a plan or node identities."""
    proposal, review = deepcopy((proposal, review))
    student, teacher = _opinions(
        room, text, proposal, review, reviewer(version), registered_rooms, counted=counted
    )
    if review["raw"] is None:
        raise ValueError("missing_pair_review")
    return _exercise(room, text, proposal, student, teacher)


def _exercise(room, text, proposal, student, teacher):
    """Exercise only exact matches already checked against the catalog."""
    agree = student is not None and student == teacher
    pair = room_pair(room, text)
    lamps = [device.name for device in room.devices if device.kind == "lamp"]
    counts = Counter()
    for states in product((False, True), repeat=2):
        powers = dict(zip(pair, states, strict=True))
        initial = {
            name: [powers.get(name, i % 2 == 0), 25 + i, 3000 + i * 50] for i, name in enumerate(lamps)
        }
        with _LampFixture(initial) as gateway:
            before = _read(gateway)
            if _frame(before) != initial:
                raise DomainError("wrong_mock_initial_state")
            dark = any(
                step["operation"] == "brightness" and not before[step["device"]]["params"]["p"]
                for step in proposal["steps"]
            )
            status, changed, restored, observed = _cycle(gateway, before, proposal, agree=agree, dark=dark)
            expected, target = _expected(initial, teacher if agree else None)
            if (
                observed != expected
                or status != target
                or changed != sum(initial[k] != expected[k] for k in lamps)
                or gateway.mock_commands_sent != (2 if changed else 0)
                or not restored
            ):
                raise DomainError("mock_rehearsal_mismatch")
            counts[status] += 1
            counts["two_changed"] += changed == 2
            counts["mock_packets"] += gateway.mock_commands_sent
    return dict(
        agreement=agree,
        configurations=4,
        mock_changed=counts["mock_changed"],
        two_changed=counts["two_changed"],
        already_at_goal=counts["already_at_goal"],
        level_requires_power=counts["level_requires_power"],
        withheld=counts["withheld"],
        mock_packets=counts["mock_packets"],
        physical_commands_sent=0,
    )


def validated_batch(inputs, proposals, reviews, *, version, place=False):
    """Validate all three streams before opening the first local test socket."""
    method = reviewer(version)
    batch = list(_trial_rows(inputs, proposals, reviews, place=place))
    seen = set()
    for room, text, plan, review, names in batch:
        _opinions(room, text, plan, review, method, names)
        if review["request_binding"] in seen or review["raw"] is None:
            raise ValueError("missing_or_repeated_pair")
        seen.add(review["request_binding"])
    return batch


def run_batch(inputs, proposals, reviews, *, version, place=False):
    batch = validated_batch(inputs, proposals, reviews, version=version, place=place)
    counts = Counter()
    for room, text, plan, review, names in batch:
        counts.update(rehearse_pair(room, text, plan, review, version=version, registered_rooms=names))
    return dict(evidence="synthetic_catalog_lamps", version=version, cases=len(batch), counts=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=VERSIONS, required=True)
    parser.add_argument("--place", action="store_true", help="Require bound location-checked 9B receipts.")
    for name in ("inputs", "proposals", "reviews"):
        parser.add_argument("--" + name, required=True, nargs=2, metavar=("PRIVATE_JSONL", "EXPECTED_SHA256"))
    args = parser.parse_args()
    print(json.dumps(run_batch(**vars(args)), sort_keys=True))


if __name__ == "__main__":
    main()
