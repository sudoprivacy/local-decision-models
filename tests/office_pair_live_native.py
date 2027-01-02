"""Run one live employee turn against the pinned Windows lamp simulator.

Only the test operator sees the declared targets. The two model transports
are provided by the caller. The operator rejects any unexpected card.
"""

from copy import deepcopy
from time import monotonic_ns

from office_pair_resident_native import _operator, employee_message, fixture_site
from office_power_native import _local_service, _read, _submit

import home_base_room_service as service  # isort: skip
from ldm.mentor import keep_review  # isort: skip


def _verify_card(card, before, expected):
    if (
        len(expected) == 2
        and all(type(v) is bool for v in expected.values())
        and len(set(expected.values())) == 1
    ):
        try:
            return _operator(card, before, expected, next(iter(expected.values())), False)
        except (KeyError, ValueError, IndexError, TypeError, AssertionError):
            pass
    return dict(decisions=[dict(type="reject")])


def _restore(send, tmp_path, row, gateway, legacy, ids, handles, before, after, packets):
    # Restore only independently verified simulated power differences, even
    # if they were not the intended targets. Never claim product rollback.
    assert set(before) == set(after) and all(before[n][1:] == after[n][1:] for n in before)
    changes = tuple((n, before[n][0]) for n in before if before[n][0] is not after[n][0])
    n_packets = len(packets)
    if changes:
        assert len(changes) <= 2
        with _local_service(gateway, legacy, tmp_path / "recovery.json") as port:
            _submit(
                send,
                port,
                handles,
                "恢复模拟房间电源",
                row["message"] + "-restore",
                0,
                changes,
                after,
                tally={"verified_replays": 0},
            )
        assert len(packets) == n_packets + 1
        assert {v["id"] for v in packets[-1]} == {ids[n] for n, _ in changes}
    assert _read(gateway, ids) == before and gateway.mock_commands_sent == len(packets)


def exercise_live(
    send, lamp_group, request, monkeypatch, tmp_path, *, text, initial, expected, context, planner, reviewer
):
    gateway, legacy, ids, handles, packets, before, server = fixture_site(
        lamp_group, request, monkeypatch, initial
    )
    assert all(n in before and n in text and (p is None or type(p) is bool) for n, p in expected.items())
    row = employee_message(text, before, handles, server, context)
    start = monotonic_ns()
    output = send(row)
    events = []
    plans = []
    review = None
    nonces = set()
    card = None
    for _ in range(10):
        if "calls" in output:
            break
        (phase,) = output
        data = output[phase]
        began = monotonic_ns()
        if phase in ("planner", "reviewer"):
            assert not packets and data["text"] == text
            nonce = data["id" if phase == "planner" else "request_id"]
            assert nonce not in nonces
            nonces.add(nonce)
        if phase == "planner":
            assert len(plans) < 2
            result = planner(data)
            plans.append(service.unpack(data, result)["plan"])
        elif phase == "reviewer":
            assert len(plans) == 1 and review is None and data["lamps"] == before
            result = reviewer(data)
            keep_review.checked(data, result)
            review = result["pair"]["evidence"]
        elif phase == "sample":
            assert data is True
            result = _read(gateway, ids)
        elif phase == "card":
            assert not packets and card is None and review is not None
            result = _verify_card(data, before, expected)
            card = result["decisions"][0]["type"]
        else:
            raise AssertionError("unexpected_phase")
        events.append((phase, round((monotonic_ns() - began) / 1e6)))
        output = send(result)
    assert "calls" in output and plans
    elapsed = round((monotonic_ns() - start) / 1e6)
    after = _read(gateway, ids)
    sent = deepcopy(packets)
    assert len(sent) == gateway.mock_commands_sent
    _restore(send, tmp_path, row, gateway, legacy, ids, handles, before, after, packets)
    names = {identity: name for name, identity in ids.items()}
    commands = []
    for packet in sent:
        assert len({v["id"] for v in packet}) == len(packet)
        for node in packet:
            assert node["nt"] == 2 and set(node["set"]) == {"p"} and type(node["set"]["p"]) is bool
            commands.append((names[node["id"]], node["set"]["p"]))
    return dict(
        plans=plans,
        review=review,
        card=card,
        before=before,
        after=after,
        outputs=output,
        events=events,
        commands=commands,
        packets=len(sent),
        elapsed_ms=elapsed,
    )
