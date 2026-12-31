"""Synthetic whole-turn checks for the named-lamp projection, without keys or network."""

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from office_room_inputs import records

NOW = datetime(2026, 12, 31, tzinfo=UTC)


def test_web_projection_does_not_load_training_stack(monkeypatch):
    import subprocess
    import sys

    base = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(base / "scripts"))
    import home_base_duration
    import home_base_lamp_session

    assert home_base_lamp_session._DURATION == home_base_duration._DURATION
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys; sys.path[:0]=sys.argv[1:]; import home_base_lamp_session; "
            "from ldm.mentor import keep_review; "
            "assert not {'torch','transformers','peft','home_base_duration'} & sys.modules.keys()",
            str(base / "src"),
            str(base / "scripts"),
        ],
        check=True,
    )


@pytest.fixture
def sample(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_session as lights
    import home_base_room_service as service

    doc = next(records())
    doc.pop("text")
    doc["snapshot"]["devices"].extend(
        dict(label=label, display_name=name, product_type=3, state={})
        for label, name in [("灯2", "吧台灯"), ("灯3", "走廊灯")]
    )
    path = tmp_path / "room.json"
    path.write_bytes(service.encoded(doc))
    pin = service.sha(path.read_bytes())
    data = deepcopy(doc["snapshot"])
    data["observed_at"] = NOW.isoformat()
    nodes = {}
    for d in data["devices"]:
        d["online"] = True
        if d["product_type"] == 3:
            d["state"] = dict(power=True, brightness_percent=60, color_temperature_kelvin=4300)
            nodes[d["display_name"]] = d
    data["devices"].reverse()

    def run(text, steps, keep=(), *, route="write", scoped=0, bad=None, packet_options=False, **overrides):
        options = dict(
            source=path,
            catalog_pin=pin,
            kit_pin="a" * 64,
            registered_names=True,
            lamp_sets=True,
            room=doc["room"],
            now=NOW,
        )
        req = service.packet(
            "a" * 64, pin, text, registered_names=True, lamp_sets=True, room_options=packet_options
        )
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            route=route,
            executed=False,
            request_binding="1" * 64,
            inference_ms=25,
            preserve=list(keep),
            steps=steps,
        )
        reply = dict(
            schema=req["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=30,
            batches=1,
            scope_batches=scoped,
            binding=service.wire.digest([req, plan, 30, 1, scoped]),
        )
        if bad == "text":
            text += "。"
        if bad == "nonce":
            req["id"] = "f" * 32
        if bad == "executed":
            plan["executed"] = True
        return lights.project(req, reply, text, data, **(options | overrides))

    return run, data, nodes


def step(name, operation, **options):
    return dict(device=name, operation=operation, **options)


def test_room_options_are_bound_in_named_lamp_projection(sample):
    run, _, _ = sample
    args = ("关掉灯1，吧台灯保持原样", [step("阅读灯", "off")], ["吧台灯"])
    with pytest.raises(ValueError):
        run(*args, packet_options=True)
    accepted = run(*args, packet_options=True, room_options=True)
    assert accepted.status == "proposed" and accepted.preserve == ("吧台灯",)
    assert accepted.changes[0].label == "灯1" and accepted.changes[0].value is False
    with pytest.raises(ValueError):
        run(*args, room_options=True)
    assert run(*args, packet_options=True, room_options=True, scoped=1).status == "unresolved_scope"


def test_preserve_and_already_there(sample):
    run, data, nodes = sample
    before = deepcopy(data)
    args = ("关掉灯1，吧台灯保持原样", [step("阅读灯", "off")], ["吧台灯"])
    p = run(*args)
    assert p.status == "proposed" and p.preserve == ("吧台灯",) and p.changes == p.goals
    assert len(p.goals) == 1 and p.goals[0].name == "阅读灯" and p.goals[0].label == "灯1"
    assert p.goals[0].value is False and p.goals[0].before is True
    assert len(p.initial) == 3 and before == data
    nodes["阅读灯"]["state"]["power"] = False
    p = run(*args)
    assert p.status == "already_at_goal" and not p.changes and len(p.goals) == 1 and p.preserve == ("吧台灯",)


def test_preflight_never_returns_the_first_half(sample):
    run, _, nodes = sample
    pair = [step("阅读灯", "off"), step("吧台灯", "brightness", value=39)]
    args = ("请关灯1，灯2亮度改为39%", pair)
    p = run(*args)
    assert [(g.label, g.field, g.value) for g in p.changes] == [
        ("灯1", "power", False),
        ("灯2", "brightness_percent", 39),
    ]
    nodes["吧台灯"]["state"]["brightness_percent"] = 39
    p = run(*args)
    assert len(p.goals) == 2 and len(p.changes) == 1 and p.changes[0].name == "阅读灯"
    nodes["吧台灯"]["state"]["power"] = False
    p = run(*args)
    assert p.status == "level_requires_power" and not p.goals and not p.changes


@pytest.mark.parametrize(
    "text,steps,keep",
    [
        ("关阅读灯，吧台灯别动", [step("阅读灯", "off")], []),
        ("关阅读灯", [step("阅读灯", "off")], ["吧台灯"]),
        ("关阅读灯", [step("走廊灯", "off")], []),
        ("关阅读灯和窗帘1", [step("阅读灯", "off"), step("窗帘1", "fully_closed")], []),
        ("关阅读灯，吧台灯调到61%", [step("阅读灯", "off"), step("吧台灯", "brightness", value=60)], []),
        ("阅读灯调到30%，关吧台灯", [step("阅读灯", "off"), step("吧台灯", "brightness", value=30)], []),
        ("关掉茶室的阅读灯", [step("阅读灯", "off")], []),
        ("20秒后关掉阅读灯", [step("阅读灯", "off")], []),
        ("把阅读灯改成50%", [step("阅读灯", "off")], []),
        (
            "阅读灯调成50%，吧台灯调成60%",
            [step("阅读灯", "brightness", value=50), step("吧台灯", "brightness", value=60)],
            [],
        ),
        ("关掉全部灯", [step("阅读灯", "off"), step("吧台灯", "off")], []),
        ("打开阅读灯背光", [step("阅读灯", "backlight_on")], []),
    ],
)
def test_incompatible_plan(sample, text, steps, keep):
    run, *_ = sample
    p = run(text, steps, keep)
    assert p.status in ("unresolved_scope", "unsupported_pair", "unsupported_action") and not p.goals


def test_keep_existing_group_and_timing_boundaries(sample):
    run, *_ = sample
    assert run("关闭阅读灯", [step("阅读灯", "off")], scoped=1).status == "unresolved_scope"
    for route in ("stop", "mentor", "inventory"):
        assert run("测试", [], route=route).status == "not_immediate"


def test_two_step_rehearsal_requires_two_eligible_distinct_goals(sample):
    from home_base_mixed import stages
    from home_base_office_power import baseline

    current = baseline()
    lit, other = [n for n, on, _, _ in current if on]
    dark = next(n for n, on, _, _ in current if not on)
    for invalid in (
        [(lit, "l", 50)],
        [(lit, "l", 50), (lit, "p", False)],
        [(lit, "l", 50), (other, "l", 70)],
        [(other, "p", False), (dark, "l", 50)],
        [(other, "p", False), ("未登记", "l", 50)],
        [(lit, "l", True), (other, "p", False)],
        [(other, "p", 0), (lit, "l", 50)],
        [(other, "p", False), (lit, "l", 101)],
    ):
        with pytest.raises(ValueError):
            stages(current, invalid)
    assert stages(current, [(lit, "p", False), (other, "l", 50)]).changes[0].name == lit
    assert stages(current, [(other, "l", 50), (lit, "p", False)]).changes[0].name == other


@pytest.mark.parametrize(
    "overrides",
    [
        dict(bad="text"),
        dict(bad="nonce"),
        dict(bad="executed"),
        dict(now=NOW + timedelta(seconds=6)),
        dict(now=NOW - timedelta(seconds=1)),
        dict(room="茶室"),
        dict(kit_pin="b" * 64),
        dict(lamp_sets=False),
        dict(registered_names=False),
        dict(catalog_pin="c" * 64),
    ],
)
def test_unbound_and_stale(sample, overrides):
    run, *_ = sample
    with pytest.raises(ValueError):
        run("请关阅读灯", [step("阅读灯", "off")], **overrides)


@pytest.mark.parametrize("drift", ["offline", "missing", "bool", "range", "type", "not_lamp"])
def test_preservation_requires_complete_independent_reading(sample, drift):
    run, data, nodes = sample
    other = nodes["走廊灯"]
    if drift == "offline":
        other["online"] = 0
    elif drift == "missing":
        other["state"].pop("color_temperature_kelvin")
    elif drift == "bool":
        other["state"]["brightness_percent"] = True
    elif drift == "range":
        other["state"]["color_temperature_kelvin"] = 7000
    elif drift == "type":
        other["state"]["power"] = 1
    else:
        next(d for d in data["devices"] if d["product_type"] == 138)["label"] = "其他"
    with pytest.raises(ValueError):
        run("关掉阅读灯，吧台灯别动", [step("阅读灯", "off")], ["吧台灯"])
