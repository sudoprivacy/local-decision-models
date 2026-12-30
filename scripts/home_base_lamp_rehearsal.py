"""Rehearse archived local lamp plans on a disposable, fixed loopback fixture.

No listener, field identity or target address may be supplied by the caller.
The atomic batch behavior is a test assumption, not a property of the real LAN.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from home_base_lamp_bridge import Comparison, compare
from home_base_prepare import private_path, sha

from ldm.contracts import DomainError
from ldm.home_base_yeelight import from_snapshot
from ldm.home_mock import MockGateway
from ldm.mentor.nine_wire import LAMPS, synthetic_room
from ldm.yeelight import exchange


@dataclass(frozen=True)
class Rehearsal:
    comparison: Comparison
    status: str
    mock_packets: int
    changed: int
    restored: bool
    after: dict = field(repr=False)
    physical_commands_sent: int = field(default=0, init=False)


class _LampFixture(MockGateway):
    """Local Pro LAN fixture with generated node IDs and at most two changes per packet."""

    def __init__(self, initial):
        super().__init__()
        self.nodes = []
        self.registered = {name: 200 + i for i, name in enumerate(initial, 1)}
        for name, (power, level, kelvin) in initial.items():
            self.nodes.append(
                dict(
                    id=self.registered[name],
                    nt=2,
                    n=name,
                    pt=3,
                    o=True,
                    params={"p": power, "l": level, "ct": kelvin},
                )
            )

    def respond(self, request):
        if type(request) is not dict or request.get("method") != "gateway_set.prop":
            return super().respond(request)
        rejected = {"id": request.get("id"), "error": "invalid_mock_batch"}
        packet = request.get("nodes")
        if set(request) != {"id", "method", "nodes"} or type(packet) is not list or len(packet) not in (1, 2):
            return rejected
        with self.lock:
            targets = {node["id"]: node for node in self.nodes}
            pending = {}
            for item in packet:
                if (
                    type(item) is not dict
                    or set(item) != {"id", "nt", "set"}
                    or type(item["nt"]) is not int
                    or item["nt"] != 2
                    or type(item["id"]) is not int
                    or item["id"] not in targets
                    or item["id"] in pending
                ):
                    return rejected
                node = targets[item["id"]]
                changes = item["set"]
                if not self.online or node["o"] is not True or type(changes) is not dict:
                    return rejected
                power = set(changes) == {"p"} and type(changes["p"]) is bool
                level = (
                    set(changes) == {"l"}
                    and type(changes["l"]) is int
                    and 1 <= changes["l"] <= 100
                    and node["params"]["p"] is True
                )
                if not (power or level):
                    return rejected
                pending[node["id"]] = changes
            for key, changes in pending.items():
                targets[key]["params"].update(changes)
            self.mock_commands_sent += 1
        return {"id": request["id"], "result": "ok"}


class _FourLamps(_LampFixture):
    """The office rehearsal always uses its original four synthetic lamps."""

    def __init__(self):
        initial = {
            row["display_name"]: tuple(
                row["state"][key] for key in ("power", "brightness_percent", "color_temperature_kelvin")
            )
            for row in synthetic_room("")["devices"]
        }
        if tuple(initial) != tuple(LAMPS):
            raise ValueError("unexpected_synthetic_lamps")
        super().__init__(initial)


def _read(gateway):
    nodes = gateway.reader().query("gateway_get.node")
    registered = gateway.registered
    for row in nodes:
        state = row.get("params")
        if (
            type(row.get("n")) is not str
            or type(row.get("id")) is not int
            or registered.get(row["n"]) != row["id"]
            or row.get("o") is not True
            or type(row.get("nt")) is not int
            or row["nt"] != 2
            or type(row.get("pt")) is not int
            or row["pt"] != 3
            or type(state) is not dict
            or set(state) != {"p", "l", "ct"}
            or type(state["p"]) is not bool
            or type(state["l"]) is not int
            or not 1 <= state["l"] <= 100
            or type(state["ct"]) is not int
            or not 2700 <= state["ct"] <= 6500
        ):
            raise DomainError("changed_mock_catalog")
    if len(nodes) != len(registered) or {row["n"] for row in nodes} != registered.keys():
        raise DomainError("changed_mock_catalog")
    return {r["n"]: r for r in nodes}


def _transition(gateway, before, after, index):
    packet = []
    for name, row in before.items():
        desired = after[name]["params"]
        changes = {k: v for k, v in desired.items() if row["params"][k] != v}
        if changes:
            packet.append(dict(id=row["id"], nt=row["nt"], set=changes))
    if packet:
        reply = exchange(*gateway.address, dict(id=index, method="gateway_set.prop", nodes=packet))
        if reply.get("result") != "ok":
            raise DomainError("missing_mock_ack")
    observed = _read(gateway)
    if observed != after:
        raise DomainError("mock_room_readback_mismatch")
    return observed, len(packet)


def _frame(rows):
    return {name: [r["params"][k] for k in ("p", "l", "ct")] for name, r in rows.items()}


def _cycle(gateway, before, proposal, *, agree, dark):
    desired = deepcopy(before)
    if not agree:
        status = "withheld"
    elif dark:
        status = "level_requires_power"
    else:
        for step in proposal["steps"]:
            props = desired[step["device"]]["params"]
            if step["operation"] == "brightness":
                props["l"] = step["value"]
            else:
                props["p"] = {"on": True, "off": False}[step["operation"]]
        status = "already_at_goal" if desired == before else "mock_changed"
    observed, count = _transition(gateway, before, desired, 2)
    final, _ = _transition(gateway, observed, before, 3)
    return status, count, final == before, _frame(observed)


def rehearse(room, text, proposal, request, reply, *, registered_rooms=(), counted_review=None):
    """Apply only exact pair matches to our fixture. Verify both readbacks, including preserved lamps."""
    proposal, request, reply = deepcopy((proposal, request, reply))
    result = compare(
        room, text, proposal, request, reply, registered_rooms=registered_rooms, counted_review=counted_review
    )
    with _FourLamps() as gateway:
        before = _read(gateway)
        if _frame(before) != request["lamps"]:
            raise ValueError("not_the_synthetic_baseline")
        status, count, restored, after = _cycle(
            gateway, before, proposal, agree=result.agreement == "equal", dark=result.dark_level_target
        )
        return Rehearsal(result, status, gateway.mock_commands_sent, count, restored, after)


def power_matrix(
    labels,
    reference,
    candidate,
    reference_scores,
    candidate_scores,
    *,
    reference_final_state=False,
    candidate_final_state=False,
):
    """Test validated fixture inputs across all four initial power states.

    This is a counterfactual comparison of archived proposals, including erroneous
    ones. It never accepts an address, maps no field IDs and uses no real lamps.
    The gold target may grade readback only, never supply a missing action.
    """
    import home_base_release_audit as release

    sources = deepcopy((labels, reference, candidate, reference_scores, candidate_scores))
    release.power_stages(
        *sources, reference_final_state=reference_final_state, candidate_final_state=candidate_final_state
    )
    return _rehearse_powers(*sources[:3])


def scope_matrix(labels, reference, candidate, reference_scores, candidate_scores):
    """Validate complete one/two-lamp quartets before opening any loopback socket."""
    import home_base_scope_stability as stability

    sources = deepcopy((labels, reference, candidate, reference_scores, candidate_scores))
    checked = stability.audit(*sources)
    return dict(_rehearse_powers(*sources[:3]), scope=checked)


def _rehearse_powers(labels, reference, candidate):
    from collections import defaultdict
    from itertools import product

    import home_base_release_audit as release

    batch = []
    for label, left, right in zip(labels, reference, candidate, strict=True):
        sample = release._label(label, left, right)
        _, item, room = release._check(sample)
        _, names, _ = release._contrast(room, sample.record["text"], item)
        slots = dict(zip(names, ("first", "second"), strict=True))
        for side, plan in (("before", item.before), ("after", item.after)):
            steps = []
            if plan.route == "write":
                for name, op in plan.steps:
                    if name not in slots or op not in ("on", "off"):
                        raise ValueError("not_a_named_power_plan")
                    steps.append(dict(device=slots[name], operation=op))
            goal = {slots[n]: op == "on" for n, op in item.goal.steps}
            preserve = {slots[n] for n in item.goal.preserve}
            batch.append((label["split"], side, goal, preserve, steps, plan == item.goal))
    stats = defaultdict(lambda: defaultdict(Counter))
    complete = [True] * len(batch)
    for first, second in product((False, True), repeat=2):
        initial = {"first": (first, 60, 3100), "second": (second, 85, 4400), "other": (True, 45, 3000)}
        with _LampFixture(initial) as gateway:
            before = _read(gateway)
            if _frame(before) != {name: list(values) for name, values in initial.items()}:
                raise DomainError("unexpected_mock_baseline")
            for i, (split, side, goal, preserve, steps, exact) in enumerate(batch):
                packets = gateway.mock_commands_sent
                status, changed, restored, observed = _cycle(
                    gateway, before, {"steps": steps}, agree=bool(steps), dark=False
                )
                sent = gateway.mock_commands_sent - packets
                if not restored or sent != 2 * bool(changed):
                    raise DomainError("mock_cycle_not_restored")
                expected = _frame(before)
                for slot, power in goal.items():
                    expected[slot][0] = power
                reached = observed == expected
                if exact and not reached:
                    raise DomainError("correct_plan_failed_readback")
                complete[i] &= reached
                t = stats[split][side]
                t["trials"] += 1
                t["restored"] += restored
                t["mock_packets_including_restore"] += sent
                t["observed_goal"] += reached
                t["wrong_write_hidden"] += bool(steps) and not exact and reached
                t["wrong_write_visible"] += bool(steps) and not exact and not reached
                t["withheld_at_goal"] += not steps and reached
                t["withheld_missing_goal"] += not steps and not reached
                t["changed_protected"] += any(observed[s][0] != initial[s][0] for s in preserve)
                t["readback_without_packet"] += status == "already_at_goal"
                t["lost_required_change"] += any(
                    observed[s][0] != v and initial[s][0] != v for s, v in goal.items()
                )
    for (split, side, _, _, steps, exact), passed in zip(batch, complete, strict=True):
        t = stats[split][side]
        t["requests"] += 1
        t["plan_exact"] += exact
        t["all_states_reached"] += passed
        t["wrong_write_requests"] += bool(steps) and not exact
    return dict(version="home.mock.power-states.v1", splits=dict(stats), physical_commands_sent=0)


def _unique(pairs):
    value = dict(pairs)
    if len(pairs) != len(value):
        raise ValueError("duplicate_key")
    return value


def _rows(path, expected):
    path = private_path(Path(path))
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 32 * 1024 * 1024:
        raise ValueError("invalid_private_fixture")
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("wrong_private_fixture")
    rows = data.splitlines()
    if not 1 <= len(rows) <= 4096:
        raise ValueError("invalid_batch_size")
    return [json.loads(line, object_pairs_hook=_unique) for line in rows]


def _place_plan(source, trial):
    """Check the room and location envelope before parsing the two independent opinions."""
    from math import isfinite

    from home_base_prepare import encoded

    fields = {"trial", "record", "location_checked", "location_withheld", "location_ms", "plan"}
    names = source.get("registered_rooms")
    if (
        type(names) is not list
        or source["room"] not in names
        or type(trial) is not dict
        or set(trial) != fields
        or trial["trial"] != "home.offline.place-preview.v1"
        or trial["record"] != sha(encoded(source))
        or type(trial["location_checked"]) is not bool
        or type(trial["location_withheld"]) is not bool
        or type(trial["location_ms"]) not in (int, float)
        or not isfinite(trial["location_ms"])
        or trial["location_ms"] < 0
        or type(trial["plan"]) is not dict
    ):
        raise ValueError("invalid_place_replay")
    plan = trial["plan"]
    route = plan.get("route")
    checked = trial["location_checked"]
    withheld = trial["location_withheld"]
    if (
        route not in ("write", "read", "stop", "mentor")
        or checked != (route in ("read", "write") or withheld)
        or (withheld and route != "stop")
        or (not checked and trial["location_ms"] != 0)
    ):
        raise ValueError("inconsistent_place_replay")
    return plan


def _trial_rows(inputs, proposals, reviews, *, counted=False, place=False):
    from home_base_scope_trial import COUNTED_TRIAL, TRIAL, VERSION

    if type(place) is not bool or (place and counted):
        raise ValueError("invalid_place_mode")
    streams = [_rows(*spec) for spec in (inputs, proposals, reviews)]
    if len({len(rows) for rows in streams}) != 1:
        raise ValueError("incomplete_batch")
    if (
        len(
            {
                peer["request"].get("schema")
                for peer in streams[2]
                if type(peer) is dict
                and type(peer.get("request")) is dict
                and type(peer["request"].get("schema")) is str
            }
        )
        > 1
    ):
        raise ValueError("mixed_review_versions")
    for source, trial, peer in zip(*streams, strict=True):
        fields = {"room", "snapshot", "text"}
        if (
            type(source) is not dict
            or not fields <= set(source) <= fields | {"registered_rooms", "registered_scenes"}
            or type(source.get("registered_scenes", [])) is not list
            or (
                "registered_rooms" in source
                and (type(source["registered_rooms"]) is not list or not source["registered_rooms"])
            )
            or type(trial) is not dict
            or (not place and trial.get("trial") not in ((COUNTED_TRIAL,) if counted else (VERSION, TRIAL)))
            or "plan" not in trial
            or type(peer) is not dict
        ):
            raise ValueError("invalid_batch_row")
        room = from_snapshot(
            source["room"], source["snapshot"], registered_scenes=tuple(source.get("registered_scenes", ()))
        )
        if counted and (
            type(trial["plan"]) is not dict
            or type(trial.get("scope_checked")) is not bool
            or type(trial.get("revision_checked")) is not bool
            or (trial["plan"].get("route") == "write" and not trial["scope_checked"])
        ):
            raise ValueError("missing_counted_checks")
        plan = _place_plan(source, trial) if place else trial["plan"]
        yield room, source["text"], plan, peer, tuple(source.get("registered_rooms", ()))


def paired_rows(inputs, proposals, reviews, *, counted_review=None):
    """Load the three pinned streams together, rejecting missing and duplicate review records."""
    from home_base_pair_methods import reviewer

    counted = counted_review is not None
    if counted:
        reviewer(counted_review)
    seen = set()
    bindings = set()
    batch = []
    for room, text, plan, peer, names in _trial_rows(inputs, proposals, reviews, counted=counted):
        if set(peer) != {"request", "reply"}:
            raise ValueError("invalid_batch_row")
        req = peer["request"]
        if type(req) is not dict or type(req.get("request_id")) is not str or req["request_id"] in seen:
            raise ValueError("invalid_or_repeated_review")
        seen.add(req["request_id"])
        if counted:
            # Validate the entire pinned batch before a fixture can open a socket.
            compare(
                room, text, plan, req, peer["reply"], registered_rooms=names, counted_review=counted_review
            )
            if plan["request_binding"] in bindings:
                raise ValueError("repeated_counted_proposal")
            bindings.add(plan["request_binding"])
        batch.append((room, text, plan, req, peer["reply"], names))
    yield from batch


def run_batch(inputs, proposals, reviews, *, counted_review=None):
    """Each argument is a (private path, expected sha256) pair. Never export per-row data."""
    counts = Counter()
    cases = 0
    for room, text, plan, req, reply, names in paired_rows(
        inputs, proposals, reviews, counted_review=counted_review
    ):
        cases += 1
        observation = rehearse(
            room, text, plan, req, reply, registered_rooms=names, counted_review=counted_review
        )
        counts[observation.status] += 1
        counts[observation.comparison.agreement] += 1
        counts["restored_or_unchanged"] += observation.restored
        counts["mock_packets"] += observation.mock_packets
        counts["changed_lamps"] += observation.changed
    return {
        "evidence": "synthetic_gateway_protocol",
        "cases": cases,
        "counts": dict(counts),
        "physical_commands_sent": 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    original = ("inputs", "proposals", "reviews")
    matrix = ("labels", "reference", "candidate", "reference_scores", "candidate_scores")
    p.add_argument(
        "--power-matrix",
        action="store_true",
        help="Replay bound two-lamp power triples against four synthetic starting states",
    )
    for name in original + matrix:
        p.add_argument("--" + name.replace("_", "-"), nargs=2, metavar=("PRIVATE_JSONL", "EXPECTED_SHA256"))
    p.add_argument("--counted-review", help="Pin one shadow reviewer for a counted two-lamp kit")
    for side in ("reference", "candidate"):
        p.add_argument("--" + side + "-final-state", action="store_true")
    args = p.parse_args()
    if not args.power_matrix and (args.reference_final_state or args.candidate_final_state):
        p.error("Final-state scoring requires a power matrix")
    names = matrix if args.power_matrix else original
    if any((getattr(args, k) is not None) != (k in names) for k in original + matrix):
        p.error("Provide exactly these file and digest pairs: " + ", ".join(names).replace("_", "-"))
    if args.power_matrix:
        if args.counted_review is not None:
            p.error("Mixed review modes")
        import home_base_release_audit as release

        try:
            result = power_matrix(
                *(release._read(Path(path), digest) for path, digest in (getattr(args, n) for n in matrix)),
                reference_final_state=args.reference_final_state,
                candidate_final_state=args.candidate_final_state,
            )
        except (
            ValueError,
            KeyError,
            IndexError,
            OSError,
            TypeError,
            OverflowError,
            RecursionError,
            DomainError,
        ):
            p.error("Invalid private power comparison or failed fixture readback.")
    else:
        result = run_batch(*(getattr(args, n) for n in names), counted_review=args.counted_review)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
