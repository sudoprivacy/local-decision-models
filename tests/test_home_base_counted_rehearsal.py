"""The counted protocol is opt-in and is never an operational field receipt."""

import json
from pathlib import Path

import pytest

from ldm import home_base as h
from ldm.home_base_yeelight import _proposal
from ldm.mentor import nine_wire


@pytest.fixture
def counted(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_rehearsal as fixture
    import home_base_pair_inventory as method

    return fixture, method


def record(text, *, level=False, index=0):
    import home_base_counted_pair as pair
    import home_base_pair_inventory as method
    import home_base_pair_shadow as shadow
    import home_base_pair_verdict as vote
    import home_base_scope_trial as trial

    room = h.Room("样板房", tuple(h.Device(n, "lamp") for n in reversed(nine_wire.LAMPS)))
    labels = vote.room_pair(room, text)
    x, y = labels
    steps = ((x, "brightness:60"), (y, "off")) if level else ((x, "on"),)
    keep = () if level else (y,)
    plan = _proposal(
        room, text, h.Decision("write", steps, keep), 7, (), pair.VERSION, pair.binding(room, text)
    )
    raw = {
        "用途": "操作",
        "范围": "本房两灯",
        "约束": "独立",
        "本次立即操作的灯": "两盏都操作" if level else x,
    }
    raw.update({x: "亮度60%" if level else "打开", y: "关闭" if level else "保留"})
    peer = shadow.archive(
        text,
        f"{index:032x}",
        vote.digest(method.question(text, labels)),
        json.dumps(raw),
        28,
        version=method.VERSION,
    )
    row = dict(
        room=room.name,
        snapshot=dict(devices=[dict(label=d.name, product_type=3, state={}) for d in room.devices]),
        text=text,
    )
    return row, dict(trial=trial.COUNTED_TRIAL, plan=plan, scope_checked=True, revision_checked=False), peer


def files(fixture, root, *rows):
    result = []
    for i, stream in enumerate(zip(*rows, strict=True)):
        raw = b"".join(json.dumps(d).encode() + b"\n" for d in stream)
        path = root / str(i)
        path.write_bytes(raw)
        result.append((path, fixture.sha(raw)))
    return result


def test_counted_power_and_brightness_projection(counted, tmp_path):
    from home_base_mixed import mixed_case
    from home_base_office_power import project

    fixture, method = counted
    a = record("灯带1开一下，灯带2保持")
    b = record("射灯调到60%，关闭筒灯", level=True, index=1)
    inputs = files(fixture, tmp_path, a, b)
    rows = list(fixture.paired_rows(*inputs, counted_review=method.VERSION))
    assert project(*rows[0][:-1], counted_review=method.VERSION).members == (("灯带1", True),)
    mixed = mixed_case(*rows[1][:-1], counted_review=method.VERSION)
    assert [(c.wire, c.goal) for c in mixed.changes] == [("l", 60), ("p", False)]
    assert project(*rows[1][:-1], counted_review=method.VERSION).status == "unsupported_property"
    result = fixture.run_batch(*inputs, counted_review=method.VERSION)
    assert result["counts"]["restored_or_unchanged"] == result["cases"] == 2
    assert result["counts"]["changed_lamps"] == 3 and result["physical_commands_sent"] == 0
    with pytest.raises(ValueError):
        fixture.run_batch(*inputs)


@pytest.mark.parametrize(
    "fault", ["format", "old_digest", "scope", "missing", "different", "repeat", "answer"]
)
def test_bad_second_record_stops_whole_counted_batch(counted, tmp_path, monkeypatch, fault):
    import home_base_pair_targets as old
    import home_base_pair_verdict as vote
    import home_base_scope_trial as trial

    fixture, method = counted
    monkeypatch.setattr(fixture, "_FourLamps", lambda: pytest.fail("opened a fixture before verification"))
    a = record("打开灯带1，灯带2别动")
    b = record(a[0]["text"] if fault == "repeat" else "打开灯带2，灯带1别动", index=1)
    source, result, peer = b
    if fault == "format":
        result["trial"] = trial.TRIAL
    elif fault == "scope":
        result["scope_checked"] = False
    elif fault == "old_digest":
        req = peer["request"]
        req["question_sha256"] = vote.digest(old.question(source["text"], ("灯带1", "灯带2")))
    elif fault == "missing":
        peer["reply"]["raw"] = None
    elif fault == "answer":
        peer["reply"]["raw"] = a[2]["reply"]["raw"]
    version = old.VERSION if fault == "different" else method.VERSION
    with pytest.raises(ValueError):
        fixture.run_batch(*files(fixture, tmp_path, a, b), counted_review=version)


def test_inventory_only_changes_prompt(counted):
    import home_base_pair_targets as old

    _, method = counted
    t = "打开灯带2，灯带1别动"
    names = ("灯带1", "灯带2")
    vanilla = old.question(t, names)
    current = method.question(t, names)
    assert current[0] != vanilla[0] and current[1:] == vanilla[1:]
    assert method.parse is old.parse


@pytest.mark.parametrize("case", ["power", "dark", "failed", "unbound", "no_check", "changed", "disagree"])
def test_preview_uses_one_bound_plan_and_never_retries_a_decline(counted, case):
    import home_base_counted_pair as pair
    import home_base_counted_preview as adapter
    from home_base_pair_verdict import digest

    from ldm.mentor import native_power, office_preview

    _, method = counted
    text = "灯带1调到60%，关闭筒灯" if case == "dark" else "打开灯带1，灯带2别动"
    row, result, peer = record(text, level=case == "dark")
    plan = result["plan"]
    plan["request_binding"] = pair.binding(adapter.ROOM, text)
    calls = []

    def submit(message):
        calls.append("9b")
        assert message == adapter.record(row["text"])
        if case == "changed":
            message["text"] = "other"
        if case == "unbound":
            plan["request_binding"] = "a" * 64
        if case == "no_check":
            result["scope_checked"] = False
        return result

    def complete(*question):
        calls.append("30b")
        assert digest(question) == peer["request"]["question_sha256"]
        if case == "failed":
            raise TimeoutError
        raw = peer["reply"]["raw"]
        if case == "disagree":
            return json.dumps(json.loads(raw) | {"灯带1": "关闭"})
        return raw

    planner = adapter.planner(submit, complete, version=method.VERSION)
    request = dict(text=text, synthetic_preview=True, schema=native_power.SCHEMA, request_id="a" * 32)
    answer = office_preview.synthetic_response(
        request, probe=lambda *_: pytest.fail("retried with another model"), pair_planner=planner
    )
    assert all(answer[k] is False for k in ("executed", "scheduled", "cloud"))
    assert calls == (["9b"] if case in {"unbound", "changed", "no_check"} else ["9b", "30b"])
    body = answer["message"]
    assert ("打开灯带1，灯带2保持不变" in body) == (case == "power")
    assert "请先开灯" not in body
    assert ("灯带1初始为关闭状态，无法直接调光" in body) == (case == "dark")
    assert ("这组操作不能按原计划执行" in body) == (case == "dark")
    assert ("关闭筒灯" in body) == (case == "dark")
