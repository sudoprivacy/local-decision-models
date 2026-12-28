"""An explicit requested state can explain a non-action in the synthetic lab."""

import json

import pytest

from ldm.mentor import native_power, nine_wire, office_preview, preview_checks, web


def calls(text, target="筒灯", action="on", *, state=None, first=None, vote=None, accepted=True):
    frame = nine_wire.synthetic_room(text)
    if state is not None:
        next(d for d in frame["devices"] if d["display_name"] == target)["state"]["power"] = state
    seen = []

    def probe(kind, data):
        seen.append(kind)
        if kind == "nine":
            assert text == data
            return dict(
                model=nine_wire.MODEL,
                executed=False,
                elapsed_ms=1,
                result=dict(action="keep", target=nine_wire.LAMPS[first or target]),
                synthetic_frame=frame,
            )
        if kind == "teacher":
            a, b = data["targets"]
            steps = [dict(target=a, action=action, value=None)] if action else []
            return json.dumps(
                dict(request_id=data["request_id"], steps=steps, preserve=[b] if steps else [a, b])
            )
        if kind == "power_check":
            assert data == text
            return vote if vote is not None else dict(target=target, power=action == "on")
        assert kind == "keep_check"
        assert data == (text, target, action == "on", "射灯")
        if isinstance(accepted, Exception):
            raise accepted
        return accepted

    return probe, seen


@pytest.mark.parametrize(
    "target,action,goal",
    [("筒灯", "on", "筒灯已开启"), ("灯带1", "off", "灯带1已关闭")],
)
def test_matching_pair_is_only_an_explanation(target, action, goal):
    text = f"{'打开' if action == 'on' else '关闭'}{target}，射灯别动"
    probe, seen = calls(text, target, action)
    result = office_preview._verified(text, probe)
    assert seen == ["nine", "teacher", "power_check", "keep_check"]
    assert result["结果"] == "verified_unchanged"
    assert result["计划"] is None
    assert goal in web.render(result) and "射灯保持原样" in web.render(result)
    request = dict(request_id="b" * 32, synthetic_preview=True, schema=native_power.SCHEMA, text=text)
    packet = office_preview.synthetic_response(request, probe=probe)
    assert packet["scheduled"] is packet["executed"] is packet["cloud"] is False
    assert goal in packet["message"] and "synthetic_frame" not in str(packet)
    # The same response never unlocks the regular plan route.
    plain = web.guarded_preview(text, probe=probe)
    assert plain["结果"] == "power_conflict" and plain["计划"] is None


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(first="射灯"), "power_conflict"),
        (dict(state=False), "power_conflict"),
        (dict(state=1), "power_conflict"),
        (dict(vote={"target": "筒灯", "power": 1}), "power_scope"),
        (dict(vote={"target": "射灯", "power": True}), "power_scope"),
        (dict(vote={"reason": "unknown_location"}), "unknown_location"),
        (dict(accepted=False), "unconfirmed_roles"),
        (dict(accepted=1), "unconfirmed_roles"),
        (dict(accepted=ValueError("bad")), "local_review_failed"),
        (dict(action=None), "no_action_identified"),
    ],
)
def test_disagreement_cannot_imply_the_request_is_satisfied(options, reason):
    text = "打开筒灯，射灯别碰"
    probe, seen = calls(text, **options)
    out = office_preview._verified(text, probe)
    assert out["计划"] is None and out["结果"] == reason
    assert "已核实灯态" not in out and "已开启" not in web.render(out)
    if reason in ("no_action_identified", "power_conflict"):
        assert seen == ["nine", "teacher"]


@pytest.mark.parametrize("bad", ["offline", "missing", "collision", "misnamed", "malformed", "wrong_kind"])
def test_require_unambiguous_online_devices_in_the_same_observation(bad):
    room = nine_wire.synthetic_room("test")
    devices = room["devices"]
    if bad == "offline":
        devices[3]["online"] = False
    elif bad == "missing":
        devices.pop(1)
    elif bad == "collision":
        devices.append(devices[3])
    elif bad == "misnamed":
        devices[1]["display_name"] = "灯带1"
    elif bad == "malformed":
        devices[3]["state"] = None
    else:
        devices[1]["product_type"] = 17
    assert not preview_checks.at_goal(room, "筒灯", True, "射灯")


@pytest.mark.parametrize(
    "field,value",
    [
        ("对筒灯的要求", "要关"),
        ("对射灯的要求", "要开"),
        ("对射灯的要求", "不明"),
        ("类别", "其他"),
        ("用途", "示例"),
        ("类别", "开关"),
        ("", ""),
    ],
)
def test_unprompted_roles_coverage_and_speech_must_agree(field, value):
    text = "打开筒灯，射灯别碰"

    def reply(system, source, schema, limit):
        assert text in source
        (key,) = schema["required"]
        role = "用途" if system == preview_checks.pair_coverage.SPEECH else key
        default = {"对筒灯的要求": "要开", "对射灯的要求": "原样", "类别": "保留", "用途": "请求"}
        return json.dumps({key: value if field == role else default[role]})

    assert preview_checks.check_unchanged(text, "筒灯", True, "射灯", complete=reply) is (not field)
