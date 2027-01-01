"""Audit simulated whole-room writes independently of the review model."""

import importlib
import json
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from ldm.mentor import native_power, nine_wire

TEXT = "射灯调到32%，把筒灯关上"
KEY = "record-0.private.json"


@pytest.fixture
def joined(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    report = importlib.import_module("home_base_mixed_report")
    cases = [[TEXT, "射灯", 32, "筒灯", "off"], ["请讲解这个用法", "no_now"]]
    scene = report.scene_catalog() | dict(office_turn="test-turn")
    room = nine_wire.synthetic_room(TEXT)
    room.update(office_turn="test-turn", observed_at="2027-01-01T00:00:00+00:00")
    room["devices"].extend(dict(product_type=i) for i in [6, 7, 7, 13, 13, 13, 13, 138, 138])
    lamps = report._lamps(nine_wire.synthetic_room(TEXT))
    after = deepcopy(lamps)
    after["射灯"][1] = 32
    after["筒灯"][0] = False
    base = dict(mode="advice", model=nine_wire.MODEL, executed=False, inference_ms=4)
    traces = [
        [
            "scene.catalog",
            9,
            [scene, TEXT],
            base | dict(revision=scene["revision"], action="delegate", scene_id=None),
        ],
        ["room.lamp_goals", 52, [room, TEXT], base | dict(observed_at=room["observed_at"], action="clarify")],
    ]
    for stage in ("pair", "plan"):
        q = dict(request_id=stage, schema=native_power.SCHEMA, text=TEXT, lamps=deepcopy(lamps))
        if stage == "pair":
            q.update(pair_only=True, observed_at=room["observed_at"])
            evidence = dict(
                source="independent_pair",
                goals={"筒灯": dict(op="off", value=None), "射灯": dict(op="bright", value=32)},
            )
        else:
            q.update(
                mixed_plan=dict(kit="b" * 64, catalog="c" * 64, labels=nine_wire.LAMPS),
                observed_at="2027-01-01T00:00:01+00:00",
            )
            evidence = dict(
                source=report.SOURCE,
                steps=[
                    dict(device="筒灯", operation="off"),
                    dict(device="射灯", operation="brightness", value=32),
                ],
                inference_ms=2,
                request_binding="f" * 64,
            )
        a = {k: q[k] for k in ("request_id", "schema", "observed_at")}
        a.update(review=None, executed=False, evidence=evidence, binding=native_power._binding(q))
        traces.append([stage, 23, q, a])
    record = dict(
        index=0,
        frames=["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"],
        posts=["pair", "plan"],
        traces=traces,
        devices=13,
        commands=2,
        restore_commands=2,
        restored=True,
        before=lamps,
        after=after,
        answer="模拟网关确认 2 项变化",
        booking_handoff=False,
        elapsed_ms=110,
    )
    return report, cases, record


def guarded(joined, *, keep):
    report, cases, record = joined
    scene, room, pair, plan = record["traces"]
    plan[2]["mixed_plan"]["contract"] = report.GUARDED_SOURCE
    proof = plan[3]["evidence"]
    proof.update(source=report.GUARDED_SOURCE, preserve=[])
    if keep:
        text = "射灯调到32%，筒灯别动"
        cases[0][0], cases[0][4] = text, "preserve"
        scene[2][1] = room[2][1] = pair[2]["text"] = plan[2]["text"] = text
        pair[3]["evidence"]["goals"]["筒灯"]["op"] = "preserve"
        proof["steps"].pop(0)
        proof["preserve"] = ["筒灯"]
        record["after"]["筒灯"] = list(record["before"]["筒灯"])
        record.update(answer="筒灯保持不变。模拟网关确认 1 项变化", commands=1, restore_commands=1)
    for trace in (plan, pair):
        trace[3]["binding"] = native_power._binding(trace[2])
    return report, cases, record, proof


@pytest.mark.parametrize("keep", [False, True])
def test_count_changes_not_constraints(joined, keep):
    report, cases, record, _ = guarded(joined, keep=keep)
    result = report.summarize(cases, {KEY: record})
    kind = "brightness_and_keep" if keep else "brightness_and_switch"
    assert result["groups"][kind]["completed"] == 1
    assert result["simulated_changes"] == result["simulated_restores"] == (1 if keep else 2)


@pytest.mark.parametrize(
    "fault",
    ["extra", "unprotected", "other", "kelvin", "power", "brightness", "v1", "count", "message", "source"],
)
def test_protection_cannot_count_as_a_power_command(joined, fault):
    report, cases, record, proof = guarded(joined, keep=True)
    if fault == "extra":
        proof["steps"].append(dict(device="筒灯", operation="on"))
    elif fault == "unprotected":
        proof["preserve"] = []
    elif fault == "other":
        proof["preserve"] = ["灯带2"]
    elif fault in ("power", "brightness", "kelvin"):
        index = ("power", "brightness", "kelvin").index(fault)
        record["after"]["筒灯"][index] = [False, 84, 4100][index]
    elif fault == "v1":
        _, _, q, a = record["traces"][3]
        q["mixed_plan"].pop("contract")
        a["binding"] = native_power._binding(q)
        proof["source"] = report.SOURCE
        proof.pop("preserve")
    elif fault == "count":
        record.update(commands=2, restore_commands=2)
    elif fault == "message":
        record["answer"] = "模拟网关确认 1 项变化"
    else:
        proof["source"] = report.SOURCE
    with pytest.raises(ValueError):
        report.summarize(cases, {KEY: record})


def test_v2_switch_cannot_skip_second_step_or_silently_preserve(joined):
    report, cases, record, proof = guarded(joined, keep=False)
    proof["preserve"] = ["筒灯"]
    with pytest.raises(ValueError):
        report.summarize(cases, {KEY: record})
    proof["preserve"] = []
    record.update(commands=1, restore_commands=1)
    with pytest.raises(ValueError):
        report.summarize(cases, {KEY: record})


def test_missing_is_not_a_confirmed_stop_and_summary_is_aggregate(joined):
    report, cases, record = joined
    result = report.summarize(cases, {KEY: record})
    assert result["groups"] == {
        "brightness_and_switch": {"total": 1, "completed": 1},
        "control": {"total": 1, "missing": 1},
    }
    assert result["simulated_changes"] == result["simulated_restores"] == 2
    assert result["successful_ms"]["plugin"] == {"median": 110, "p90": 110}
    assert "射灯" not in json.dumps(result, ensure_ascii=False)
    assert "test-turn" not in json.dumps(result)


@pytest.mark.parametrize(
    "fault",
    [
        "bad_scope",
        "stale",
        "bad_pair",
        "bad_plan",
        "bad_link",
        "foreign",
        "restored",
        "restore_count",
        "missing_switch",
        "unrelated",
        "declined",
        "changed_clock",
        "turn",
        "words",
        "unchecked",
        "control",
        "number",
        "timing",
    ],
)
def test_no_success_for_unverified_turn(joined, fault):
    report, cases, r = joined
    t = r["traces"]
    if fault == "bad_scope":
        t[3][2]["mixed_plan"]["steps"] = []
        t[3][3]["binding"] = native_power._binding(t[3][2])
    elif fault == "stale":
        t[3][2]["observed_at"] = t[3][3]["observed_at"] = t[2][2]["observed_at"]
        t[3][3]["binding"] = native_power._binding(t[3][2])
    elif fault == "bad_pair":
        t[2][3]["evidence"]["goals"]["筒灯"]["op"] = "on"
    elif fault == "bad_plan":
        t[3][3]["evidence"]["steps"][0]["device"] = "灯带1"
    elif fault == "bad_link":
        t[2][3]["binding"] = "not-the-request"
    elif fault == "foreign":
        t[0][3]["executed"] = True
    elif fault == "restored":
        r["restored"] = False
    elif fault == "restore_count":
        r["restore_commands"] = 1
    elif fault == "missing_switch":
        r["after"]["筒灯"][0] = True
    elif fault == "unrelated":
        r["after"]["灯带1"][2] = 2700
    elif fault == "declined":
        r.update(commands=0, restore_commands=0)
    elif fault == "changed_clock":
        t[1][3]["observed_at"] = "different"
    elif fault == "turn":
        t[1][2][0]["office_turn"] = "unrelated"
    elif fault == "words":
        t[0][2][1] = "其他原话"
    elif fault == "unchecked":
        r["posts"].pop()
    elif fault == "control":
        cases[0] = [TEXT, "no_now"]
    elif fault == "number":
        r["after"]["筒灯"][0] = 0
    else:
        r["elapsed_ms"] = 5
    with pytest.raises(ValueError):
        report.summarize(cases, {KEY: r})


@pytest.mark.parametrize(
    "stage", ["before_review", "handed_off", "after_pair", "pair_declined", "after_planner"]
)
def test_handoff_and_no_command_are_distinct_from_completion(joined, stage):
    report, cases, r = joined
    n = {"before_review": 0, "handed_off": 0, "after_pair": 1, "pair_declined": 1, "after_planner": 2}[stage]
    if stage == "pair_declined":
        r["traces"][2][3]["evidence"] = dict(source="independent_pair", reason="incomplete")
    r.update(
        booking_handoff=stage == "handed_off",
        answer="" if stage == "handed_off" else "澄清",
        commands=0,
        restore_commands=0,
        posts=r["posts"][:n],
        traces=r["traces"][: n + 2],
        after=r["before"],
    )
    result = report.summarize(cases, {KEY: r})
    assert result["groups"]["brightness_and_switch"] == {"total": 1, stage: 1}
    assert not result["successful_ms"]


def test_cli_accepts_pinned_aggregates_only(joined, tmp_path, monkeypatch, capsys):
    report, cases, r = joined
    args = ["report"]
    for name, data in (("cases", cases), ("records", {KEY: r})):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(data), encoding="utf8")
        args.extend(["--" + name, str(path), "--" + name + "-sha256", sha256(path.read_bytes()).hexdigest()])
    monkeypatch.setattr(sys, "argv", args)
    report.main()
    assert json.loads(capsys.readouterr().out)["simulated_changes"] == 2
    args[-1] = "0" * 64
    with pytest.raises(SystemExit):
        report.main()
    err = capsys.readouterr()
    assert err.out == "" and TEXT not in err.err and "test-turn" not in err.err


@pytest.fixture
def transition(joined):
    report, cases, candidate, _ = guarded(joined, keep=True)
    candidate["traces"][1][3]["target"] = nine_wire.LAMPS["射灯"]
    baseline = deepcopy(candidate)
    baseline.update(
        commands=0, restore_commands=0, after=deepcopy(baseline["before"]), posts=["pair"], answer="停止"
    )
    baseline["traces"].pop()
    for leg in baseline["traces"][:2]:
        leg[2][0]["office_turn"] = "earlier"
    _, _, q, a = baseline["traces"][2]
    q["request_id"] = a["request_id"] = "old-pair"
    a["binding"] = native_power._binding(q)
    ctrl = deepcopy(baseline)
    ctrl.update(index=1, posts=[], traces=ctrl["traces"][:2])
    for leg in ctrl["traces"]:
        leg[2][0]["office_turn"] = "control"
        leg[2][1] = cases[1][0]
    return report, cases, {KEY: candidate, "record-1.private.json": ctrl}, {KEY: baseline}


def test_replay_separates_new_inputs_from_matching_primary_and_pair(transition):
    report, cases, records, earlier = transition
    out = report.compare_replay(cases, records, cases[:1], earlier)
    assert out["transitions"] == {"same_named_vote_and_pair": 1}
    assert out["matched_success_ms"] == {"count": 0, "stages": {}}
    assert out["completed_after_named_clarification"] == {"replayed": 1}
    assert out["previous"]["simulated_changes"] == out["new"]["simulated_changes"] == 0
    assert out["replayed"]["simulated_changes"] == out["overall"]["simulated_restores"] == 1
    assert "射灯" not in json.dumps(out, ensure_ascii=False)


def test_compare_latency_only_on_shared_successes(transition):
    report, cases, records, earlier = transition
    old = earlier[KEY] = deepcopy(records[KEY])
    old["elapsed_ms"] += 90
    old["traces"][2][1] += 100
    old["traces"][3][1] -= 10
    for leg in old["traces"][:2]:
        leg[2][0]["office_turn"] = "previous"
    for leg in old["traces"][2:]:
        q, a = leg[2:]
        q["request_id"] = a["request_id"] = "previous-" + leg[0]
        a["binding"] = native_power._binding(q)
    out = report.compare_replay(cases, records, cases[:1], earlier)
    timing = out["matched_success_ms"]
    assert timing["count"] == 1
    assert timing["stages"]["plugin"] == {
        "previous": {"median": 200, "p90": 200},
        "replayed": {"median": 110, "p90": 110},
        "median_delta": -90,
        "faster": 1,
        "slower": 0,
        "unchanged": 0,
    }
    assert timing["stages"]["pair"]["median_delta"] == -100
    assert timing["stages"]["plan"]["slower"] == 1
    assert timing["stages"]["room"]["unchanged"] == 1


def test_median_of_per_turn_deltas_is_not_difference_of_medians(joined):
    report, *_ = joined
    timing = report._matched_timing([([a] * 5, [b] * 5) for a, b in [(100, 80), (200, 210), (300, 80)]])
    stats = timing["stages"]["plugin"]
    assert stats["median_delta"] == -20
    assert stats["previous"]["median"] == 200 and stats["replayed"]["median"] == 80
    assert stats["faster"] == 2 and stats["slower"] == 1 and stats["unchanged"] == 0


@pytest.mark.parametrize("fault", ["target", "opinion", "observation", "planned"])
def test_replay_does_not_credit_a_changed_decision_to_the_plugin(transition, fault):
    report, cases, records, earlier = transition
    traces = earlier[KEY]["traces"]
    if fault == "target":
        traces[1][3]["target"] = "clarify"
    elif fault == "opinion":
        traces[2][3]["evidence"] = dict(source="independent_pair", reason="incomplete")
    elif fault == "observation":
        traces[1][2][0]["devices"][-1]["online"] = False
    else:
        traces.append(deepcopy(records[KEY]["traces"][-1]))
        q, a = traces[-1][2:]
        q["request_id"] = a["request_id"] = "earlier-plan"
        a["binding"] = native_power._binding(q)
        earlier[KEY]["posts"].append("plan")
    result = report.compare_replay(cases, records, cases[:1], earlier)
    assert result["transitions"] == {"other_gain": 1}


@pytest.mark.parametrize("fault", ["missing", "changed", "reused", "wrong_lamp", "metadata", "mixed_kits"])
def test_replay_rejects_inconsistent_trials(transition, fault):
    report, cases, records, earlier = transition
    prior = deepcopy(cases[:1])
    if fault == "missing":
        del records["record-1.private.json"]
    elif fault == "changed":
        prior[0][2] += 1
    elif fault == "reused":
        for leg in earlier[KEY]["traces"][:2]:
            leg[2][0]["office_turn"] = "test-turn"
    elif fault == "wrong_lamp":
        records[KEY]["traces"][1][3]["target"] = nine_wire.LAMPS["筒灯"]
    elif fault == "metadata":
        records[KEY]["traces"][1][3]["power_confirmation_required"] = True
    else:
        plan = deepcopy(records[KEY]["traces"][-1])
        q, a = plan[2:]
        q["request_id"] = a["request_id"] = "earlier-plan"
        q["mixed_plan"]["kit"] = "9" * 64
        a["binding"] = native_power._binding(q)
        earlier[KEY]["posts"].append("plan")
        earlier[KEY]["traces"].append(plan)
    with pytest.raises(ValueError):
        report.compare_replay(cases, records, prior, earlier)
