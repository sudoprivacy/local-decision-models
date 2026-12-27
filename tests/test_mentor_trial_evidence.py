import json
import time
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial

import pytest

from ldm.mentor.nine_wire import LAMPS, run, synthetic_room
from ldm.mentor.power_trial import ObservedSession, Snapshot
from ldm.mentor.session import worker
from ldm.mentor.trial_operator import verified_cycle
from ldm.mentor.trial_wire import observed_runner


def cycle():
    rows = [
        dict(
            goal=state,
            submitted=True,
            message_count=3,
            owned_ack=True,
            owned_final=True,
            visible=True,
            ui_ms=2000,
            ack=True,
            attempts=1,
            ack_ms=700.5,
            observed_ms=1810.5,
            independent_reads=2,
            only_target=True,
            read_ms=[100, 101],
        )
        for state in (True, False)
    ]
    return dict(records=rows, hardware_writes=2, stage="done", restored=True, single_owner=True, seq=17)


def passes(report):
    return verified_cycle(report, prior_seq=11, power=True)


def test_only_complete_witnessed_cycle_is_reported():
    good = cycle()
    assert passes(good)
    for k in good:
        assert not passes({v: value for v, value in good.items() if v != k})
    for k in good["records"][0]:
        altered = cycle()
        del altered["records"][0][k]
        assert not passes(altered)
    assert not passes(dict(good, records=good["records"][::-1]))
    assert not passes(dict(good, error="miss"))
    assert not passes(dict(good, seq=18))
    assert not passes(dict(good, restored=1))
    assert not passes(dict(good, hardware_writes=3))
    assert not passes(dict(good, stage="restore"))
    assert not verified_cycle(good, prior_seq=11, power=False)


@pytest.mark.parametrize(
    "bad",
    [
        {"goal": 0},
        {"owned_final": False},
        {"ack": 1},
        {"attempts": True},
        {"observed_ms": 10},
        {"ack_ms": float("nan")},
        {"submitted": False},
        {"only_target": False},
        {"ui_ms": float("inf")},
        {"message_count": 4},
        {"independent_reads": 1},
        {"read_ms": [1]},
        {"ui_check_error": "unknown"},
    ],
)
def test_partial_evidence_is_not_a_completed_trial(bad):
    report = cycle()
    report["records"][1].update(bad)
    assert not passes(report)


def frame():
    return Snapshot(
        "scope",
        "id",
        time.time(),
        tuple((bool(i % 2), i * 10 + 1, 3600 + i * 125) for i in range(4)),
        "digest",
        True,
    )


def test_probe_pins_each_frame_and_sends_only_lamps_to_nine():
    traces = []

    class Probe(ObservedSession):
        def __call__(self, kind, data):
            traces.append((kind, data))

        def paired(self, raw, review):
            traces.append(("pair", raw, review))

    s = Probe()
    first = frame()
    old = s.for_frame(first)
    new = s.for_frame(replace(first, lamps=tuple(reversed(first.lamps))))
    new("nine", "new")
    old.paired("old", {"local_review": True})
    old("teacher", {"local_review": True})
    packet = traces[1][1]
    assert set(packet) == {"text", "lamps", "observed_at"}
    assert packet["text"] == "old" and packet["lamps"] != traces[0][1]["lamps"]
    assert list(packet["lamps"].values()) == list(map(list, first.lamps))
    assert traces[1][2] == traces[2][1] == {"local_review": True}
    with pytest.raises(ValueError):
        old("send", "x")
    with pytest.raises(ValueError):
        s.for_frame(replace(first, observed=first.observed - 100))


def test_worker_preserves_full_instruction_and_every_observed_state():
    seen = []

    def score(schema, data, raw):
        seen.append((schema, data, raw))
        if schema == "scene.catalog":
            return {"action": "delegate"}
        return {"action": "clarify", "observed_at": data["observed_at"]}

    f = frame()
    text = " 让射灯保持不变，把筒灯打开 "
    packet = ObservedSession().for_frame(f)._packet(text)
    packet["lamps"] = dict(reversed(list(packet["lamps"].items())))
    recorded = observed_runner(partial(run, score=score), synthetic_room, LAMPS)
    assert recorded(packet)["executed"] is False
    assert [r[2] for r in seen] == [text, text]
    room = seen[1][1]
    assert room["observed_at"] == packet["observed_at"]
    assert room["office_turn"] == seen[0][1]["office_turn"]
    assert [tuple(d["state"].values()) for d in room["devices"]] == list(f.lamps)
    assert room["devices"] != synthetic_room(text)["devices"]
    assert "observed_runner" not in worker()
    program = ObservedSession._program()
    assert "observed_runner" in program
    # The same binary accepts input on stdin. An invalid frame cannot initiate inference.
    env = {}
    exec(program.split("print('{\"ready\":true}')")[0], env)
    with pytest.raises(ValueError, match="invalid_frame"):
        env["run"](text)


def test_workspace_cannot_mix_in_defaults_or_revive_a_stale_frame():
    packet = ObservedSession().for_frame(frame())._packet("x")
    check = observed_runner(lambda *_a, **_kw: pytest.fail("should not run"), synthetic_room, LAMPS)
    for bad in [
        dict(packet, lamps={}),
        dict(packet, extra=True),
        dict(packet, observed_at=datetime.fromtimestamp(1, timezone.utc).isoformat()),
        dict(packet, observed_at="2025-05-12"),
        dict(packet, lamps={**packet["lamps"], "射灯": [0, 98, 4400]}),
    ]:
        with pytest.raises(ValueError):
            check(json.loads(json.dumps(bad)))
