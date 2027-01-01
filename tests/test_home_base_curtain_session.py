"""Synthetic packets, with no model or gateway access."""

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from office_room_inputs import records

NOW = datetime(2027, 1, 1, tzinfo=UTC)
BOTH = "把阅读灯打开，窗帘1调到41%"
POWER = dict(device="阅读灯", operation="on")
MOVE = dict(device="窗帘1", operation="position", value=41)


@pytest.fixture
def sample(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_curtain_session as curtains
    import home_base_room_service as service

    doc = next(records())
    doc.pop("text")
    file = tmp_path / "room.json"
    file.write_bytes(service.encoded(doc))
    pin = service.sha(file.read_bytes())
    obs = deepcopy(doc["snapshot"])
    obs["observed_at"] = NOW.isoformat()
    rows = {d["label"]: d for d in obs["devices"]}
    for d in obs["devices"]:
        d["online"] = True
    rows["灯1"]["state"] = dict(power=False, brightness_percent=50, color_temperature_kelvin=4200)
    rows["窗帘1"]["state"] = dict(position_percent=25, target_position_percent=25, travel_calibrated=True)
    obs["devices"].reverse()

    def run(text=BOTH, steps=(POWER, MOVE), *, keep=(), scopes=0, route="write", **overrides):
        options = dict(
            source=file,
            catalog_pin=pin,
            kit_pin="a" * 64,
            room=doc["room"],
            now=NOW,
            registered_names=True,
            lamp_sets=True,
            room_options=True,
        )
        request = service.packet(
            "a" * 64, pin, text, registered_names=True, lamp_sets=True, room_options=True
        )
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            route=route,
            executed=False,
            inference_ms=25,
            request_binding="1" * 64,
            preserve=list(keep),
            steps=list(steps),
        )
        answer = dict(
            schema=request["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=30,
            batches=1,
            scope_batches=scopes,
            binding=service.wire.digest([request, plan, 30, 1, scopes]),
        )
        return curtains.project(request, answer, text, obs, **(options | overrides))

    return run, obs, rows


@pytest.mark.parametrize("power", [False, True])
@pytest.mark.parametrize("position", [0, 41, 100])
@pytest.mark.parametrize("reverse", [True, False])
def test_complete_pair_and_noop_members(sample, power, position, reverse):
    run, obs, rows = sample
    rows["灯1"]["state"]["power"] = power
    rows["窗帘1"]["state"].update(position_percent=position, target_position_percent=position)
    before = deepcopy(obs)
    pair = (MOVE, POWER) if reverse else (POWER, MOVE)
    result = run(BOTH.replace("阅读灯", "灯1"), pair)
    assert tuple(g.name for g in result.goals) == tuple(s["device"] for s in pair)
    assert {g.label: g.value for g in result.goals} == {"灯1": True, "窗帘1": 41}
    assert len(result.changes) == int(not power) + int(position != 41)
    assert result.status == ("proposed" if result.changes else "already_at_goal")
    assert result.pause is None and obs == before


@pytest.mark.parametrize(
    "operation,text,expected", [("fully_open", "拉开窗帘1", 100), ("fully_closed", "合上窗帘1", 0)]
)
def test_pro_only_endpoints(sample, operation, text, expected):
    run, _, rows = sample
    step = dict(device="窗帘1", operation=operation)
    assert not run(text, [step]).goals
    for direction in [None, 100]:
        rows["窗帘1"]["state"]["fully_open_at_percent"] = direction
        (g,) = run(text, [step], pro_lan=True).goals
        assert g.field == "position_percent" and g.before == 25 and g.value == expected
    for bad in [0, False, True, 99, "100", 100.0]:
        rows["窗帘1"]["state"]["fully_open_at_percent"] = bad
        assert run(text, [step], pro_lan=True).status == "conflicting_direction"
    with pytest.raises(ValueError, match="profile"):
        run(text, [step], pro_lan=1)


@pytest.mark.parametrize("start,target", [(42, 80), (74, 0), (25, 25)])
def test_pause_never_means_position_or_done(sample, start, target):
    run, _, rows = sample
    rows["窗帘1"]["state"].update(position_percent=start, target_position_percent=target)
    halt = dict(device="窗帘1", operation="halt")
    text = "窗帘1停一下"
    assert run(text, [halt]).pause is None
    result = run(text, [halt], pro_lan=True)
    assert not result.goals and result.status == "pause_requires_action"
    assert (result.pause.label, result.pause.current, result.pause.target) == ("窗帘1", start, target)
    result = run("打开阅读灯，窗帘1停一下", [POWER, halt], pro_lan=True)
    assert not result.goals and result.pause is None


@pytest.mark.parametrize(
    "fault",
    [
        {"position_percent": True},
        {"position_percent": -1},
        {"target_position_percent": 101},
        {"travel_calibrated": 1},
        {"target_position_percent": 25.0},
        {"target_position_percent": 26},
    ],
)
def test_never_drop_invalid_curtain_and_keep_lamp(sample, fault):
    run, _, rows = sample
    rows["窗帘1"]["state"].update(fault)
    result = run()
    assert not result.goals and result.status in ("unverified_curtain", "moving_curtain")


def test_unsupported_or_lost_target_stops_the_whole_turn(sample):
    run, _, rows = sample
    for text, steps in [
        (BOTH, [POWER]),
        (BOTH, [MOVE]),
        (BOTH, [dict(MOVE, value=42), POWER]),
        ("茶室" + BOTH, [POWER, MOVE]),
        ("10秒后" + BOTH, [POWER, MOVE]),
        ("打开阅读灯，窗帘1调到41%，开关面板1也动一下", [POWER, MOVE]),
        (BOTH, [dict(POWER, operation="backlight_on"), MOVE]),
        (BOTH, [POWER, dict(device="窗帘1", operation="fully_open")]),
        ("窗帘1调到41%，阅读灯调到33%", [MOVE, dict(POWER, operation="brightness", value=33)]),
    ]:
        assert not run(text, steps, pro_lan=True).goals
    assert not run(scopes=1).goals
    assert not run("阅读灯别动，窗帘1调到41%", [MOVE], keep=["阅读灯"]).goals
    assert not run("别动", [], route="stop").goals
    rows["窗帘1"]["online"] = False
    assert not run().goals
    rows["窗帘1"]["online"] = True
    rows["灯1"]["online"] = False
    with pytest.raises(ValueError, match="lamp_reading"):
        run()


def test_reject_unbound_inputs(sample):
    run, obs, _ = sample
    for fault in (
        dict(room="其他"),
        dict(kit_pin="e" * 64),
        dict(room_options=False),
        dict(now=NOW + timedelta(seconds=6)),
        dict(now=NOW - timedelta(seconds=1)),
    ):
        with pytest.raises(ValueError):
            run(**fault)
    obs["devices"].pop()
    with pytest.raises(ValueError, match="different_catalog"):
        run()


@pytest.mark.parametrize(
    "fault,outcome",
    [
        ("none", "stationary_before_target"),
        ("ack", "unverified_action"),
        ("wrong_id", "unverified_action"),
        ("position", "unverified_action"),
        ("adjacent", "unverified_time"),
        ("stale", "unverified_time"),
        ("reversed", "unverified_time"),
        ("offline", "unverified_readback"),
        ("noise", "other_state_changed"),
        ("different", "different_inventory"),
        ("continued", "unsettled"),
        ("old_target", "unsettled"),
        ("arrived", "unverified_interruption"),
        ("opposite", "unverified_interruption"),
        ("no_motion", "no_travel_evidence"),
    ],
)
def test_pause_evidence(sample, fault, outcome):
    run, obs, rows = sample
    import home_base_curtain_session as curtains

    rows["窗帘1"]["state"].update(target_position_percent=25 if fault == "no_motion" else 80)
    proposal = run("暂停窗帘1", [dict(device="窗帘1", operation="halt")], pro_lan=True)
    order = list(rows)
    registration = dict(
        room_id=1,
        read_nodes=[
            dict(room_id=1, label=name, node_id=i + 1, product_type=rows[name]["product_type"])
            for i, name in enumerate(order)
        ],
    )
    target = order.index("窗帘1") + 1
    item = dict(id=target, nt=2, action={"motorAdjust": {"type": "pause"}})
    frame = dict(id=15, method="gateway_set.prop", nodes=[item])
    ack = dict(id=15, result="ok")

    def settle(pos, ms):
        after = deepcopy(obs)
        after["observed_at"] = (NOW + timedelta(milliseconds=ms)).isoformat()
        ptr = next(d for d in after["devices"] if d["product_type"] == 6)
        ptr["state"].update(position_percent=pos, target_position_percent=pos)
        return after, ptr

    pos = {"opposite": 20, "arrived": 80}.get(fault, 27)
    first, _ = settle(pos, 100)
    second, last = settle(35 if fault == "continued" else pos, 400)
    if fault == "ack":
        ack = None
    if fault == "wrong_id":
        item["id"] += 1
    if fault == "position":
        del item["action"]
        item["set"] = {"tp": 25}
    if fault == "adjacent":
        second, _ = settle(pos, 101)
    if fault == "reversed":
        first, second = second, first
    if fault == "offline":
        last["online"] = False
    if fault == "noise":
        next(d for d in second["devices"] if d["product_type"] == 3)["state"]["power"] = True
    if fault == "different":
        last["display_name"] = "另一幅帘"
    if fault == "old_target":
        last["state"]["target_position_percent"] = 80
    report = curtains.audit_pause(
        proposal.pause,
        registration=registration,
        expected_id=15,
        sent=frame,
        ack=ack,
        before=obs,
        first=first,
        second=second,
        now=NOW + timedelta(seconds=6 if fault == "stale" else 1),
    )
    assert report == outcome
    if fault == "none":
        registration["read_nodes"][0]["room_id"] = True
        with pytest.raises(ValueError, match="ambiguous_site_identity"):
            curtains.audit_pause(
                proposal.pause,
                registration=registration,
                expected_id=15,
                sent=frame,
                ack=ack,
                before=obs,
                first=first,
                second=second,
                now=NOW + timedelta(seconds=1),
            )
