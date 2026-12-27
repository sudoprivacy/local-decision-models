import json
import time
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial

import pytest

from ldm.mentor.nine_wire import LAMPS, run, synthetic_room
from ldm.mentor.power_trial import ObservedSession, Snapshot
from ldm.mentor.session import worker
from ldm.mentor.trial_operator import verified_cycle, verified_daily_cycles, verified_native_cycles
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


def native_events():
    events = []
    for i, name in enumerate(("灯带1", "射灯")):
        report = cycle()
        review = dict(
            native_review_ms=700, native_dgx_ms=600, native_confirmation_ms=150, native_reused_room=1
        )
        report.update(
            lamp=name, seq=17 + i * 6, costs=[review, {}, review.copy(), {}], raw_matches=[True, True]
        )
        events.extend(
            [dict(stage="cycle", result=report), dict(verified=True, independent=dict.fromkeys(LAMPS, "off"))]
        )
    end = dict(
        stage="done", seq=23, completed=2, window_closed=True, restored=True, records=[], hardware_writes=0
    )
    return [*events, dict(stage="report", result=end), dict(final=dict.fromkeys(LAMPS, "off"))]


def test_window_must_match_the_declared_lamps_and_consecutive_turns():
    events = native_events()
    names = ("灯带1", "射灯")
    assert verified_native_cycles(events, prior_seq=11, targets=names)
    for targets in ((), names[::-1], names[:1], ("射灯", "射灯"), ("灯带1", "空调"), ([],)):
        assert not verified_native_cycles(events, prior_seq=11, targets=targets)
    for index in range(len(events)):
        assert not verified_native_cycles(events[:index] + events[index + 1 :], prior_seq=11, targets=names)
    assert not verified_native_cycles(events, prior_seq=12, targets=names)


def test_ordinary_employee_rollout_requires_independent_inspections_and_no_trial():
    entries = native_events()
    start = dict(stage="inspect", mode="review", match=True, seq=11, baseline=True, online=13, all_off=True)
    finish = start | {"seq": 23}
    names = ("灯带1", "射灯")

    def valid(before=start, after=finish):
        return verified_daily_cycles(entries, before=before, after=after, targets=names)

    assert not valid()
    report = entries[-2]["result"]
    report["profile_unchanged"] = True
    assert not valid()
    del report["window_closed"]
    assert valid()
    assert not verified_native_cycles(entries, prior_seq=11, targets=names)
    for change in (
        dict(mode="preview"),
        dict(stage="configure"),
        dict(match=False),
        dict(baseline=False),
        dict(online=12),
        dict(all_off=False),
        dict(seq=24),
        dict(error="changed"),
    ):
        assert not valid(before=start | change)
        assert not valid(after=finish | change)
    entries[0]["result"]["costs"][0]["native_reused_room"] = 0
    assert not valid()


@pytest.mark.parametrize(
    "path,value",
    [
        ((0, "result", "raw_matches", 1), 1),
        ((0, "result", "records", 1, "only_target"), False),
        ((0, "result", "costs", 0, "native_reused_room"), True),
        ((0, "result", "costs", 2, "native_confirmation_ms"), -1),
        ((0, "result", "costs", 2, "native_review_ms"), float("nan")),
        ((0, "result", "costs", 1), {"native_dgx_ms": 15}),
        ((1, "independent", "筒灯"), "on"),
        ((2, "result", "seq"), 24),
        ((2, "result", "lamp"), "灯带1"),
        ((3, "verified"), False),
        ((4, "result", "window_closed"), False),
        ((4, "result", "hardware_writes"), 1),
        ((4, "result", "hardware_writes"), False),
        ((4, "result", "records"), [{"ack": True}]),
        ((4, "result", "completed"), 1),
        ((4, "result", "error"), "unknown"),
        ((5, "final"), {"灯带1": "off", "射灯": "off"}),
    ],
)
def test_window_rejects_missing_or_misattributed_evidence(path, value):
    events = native_events()
    obj = events
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value
    assert not verified_native_cycles(events, prior_seq=11, targets=("灯带1", "射灯"))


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
