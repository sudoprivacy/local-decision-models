"""Synthetic protocol regressions for the three-check kit plus a scope referee."""

from pathlib import Path

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_channel_pair as pair

    return pair


TEXT = "打开灯带1，灯带2不用调"
NAMES = ("灯带1", "灯带2")


def reply(m, text=TEXT):
    return {
        "trial": m.channel.alternative.VERSION,
        "channel_consensus": False,
        "plan": dict(
            mode="advice",
            executed=False,
            request_binding=m.channel.turn.binding(m.ROOM, text),
            route="write",
            schema=m.channel.turn.VERSION,
            steps=[dict(device="灯带1", operation="on")],
            preserve=["灯带2"],
            inference_ms=5,
        ),
    }


def test_binding_both_models_to_the_socket(m):
    first, second = "a" * 64, "b" * 64
    candidate = m.identity(first, second)
    assert len(candidate) == 64 and candidate not in (first, second)
    assert candidate != m.identity(second, first)
    assert candidate != m.identity(first, first)
    with pytest.raises(ValueError, match="invalid_preview_digest"):
        m.identity(first, "  ")


@pytest.mark.parametrize("reverse", [False, True])
def test_real_wire_keeps_full_ordered_pair(m, reverse):
    text = "灯带2不用调，打开灯带1" if reverse else TEXT
    names = NAMES[::-1] if reverse else NAMES
    calls = []

    def submit(row):
        calls.append(row)
        assert row["text"] == text and m.channel._input(row) == m.ROOM
        return reply(m, text)

    assert m.propose(text, names, submit) == [["灯带1", "on", None], ["灯带2", "preserve", None]]
    assert len(calls) == 1


@pytest.mark.parametrize(
    "fault", ["channel", "version", "actor", "edited", "stale", "foreign", "incomplete", "action", "names"]
)
def test_malformed_candidate_never_reaches_reviewer(m, fault):
    def submit(row):
        result = reply(m)
        plan = result["plan"]
        if fault == "channel":
            result["channel_consensus"] = True
        elif fault == "version":
            result["trial"] = m.channel.VERSION
        elif fault == "actor":
            result["actor"] = "unexpected"
        elif fault == "edited":
            row["text"] += "。"
        elif fault == "stale":
            plan["request_binding"] = "b" * 64
        elif fault == "foreign":
            plan["steps"][0]["device"] = "筒灯"
        elif fault == "incomplete":
            plan["preserve"] = []
        elif fault == "action":
            plan["executed"] = True
        elif fault == "names":
            pytest.fail("should decline before scoring")
        return result

    with pytest.raises(ValueError):
        m.propose(TEXT, NAMES[::-1] if fault == "names" else NAMES, submit)


@pytest.mark.parametrize("route", ["mentor", "stop"])
def test_abstentions_have_no_immediate_goals(m, route):
    ans = reply(m)
    ans["plan"].update(route=route, steps=[], preserve=[])
    expected = {"route": "mentor"} if route == "mentor" else None
    assert m.propose(TEXT, NAMES, lambda _: ans) == expected


@pytest.mark.parametrize("op", ["brightness", "kelvin"])
def test_limitations_do_not_turn_into_a_partial_command(m, op):
    text = "灯带1调到30%，灯带2调到40%" if op == "brightness" else "灯带1设成3000K，灯带2打开"
    ans = reply(m, text)
    ans["plan"].update(
        steps=[
            dict(device=NAMES[0], operation=op, value=30 if op == "brightness" else 3000),
            dict(device=NAMES[1], operation=op, value=40)
            if op == "brightness"
            else dict(device=NAMES[1], operation="on"),
        ],
        preserve=[],
    )
    assert m.propose(text, NAMES, lambda _: ans) is None


def bundle_reply(m, row, *, route="write"):
    from home_base_contact_preview import SCOPE_VERSION

    plan = reply(m, row["text"])["plan"]
    if route != "write":
        plan.update(route=route, steps=[], preserve=[])
    return dict(
        trial=SCOPE_VERSION,
        plan=plan,
        record=m.sha(m.encoded(row)),
        review_ms=1.2,
        paired_contacts=False,
        direction_check="outside",
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_bundle_preserve_binds_input_order_and_actual_operation(m, reverse):
    text = "灯带2不用调，打开灯带1" if reverse else TEXT
    calls = []

    def submit(row):
        calls.append(row)
        assert row == dict(m.record(text), registered_rooms=[m.ROOM.name])
        return bundle_reply(m, row)

    names = NAMES[::-1] if reverse else NAMES
    assert m.propose_bundle(text, names, submit) == [["灯带1", "on", None], ["灯带2", "preserve", None]]
    assert len(calls) == 1


@pytest.mark.parametrize(
    "fault",
    ["binding", "scope", "timer", "channel", "stale", "mutation", "extra", "executed", "missing", "version"],
)
def test_bundle_pair_requires_an_unmodified_lamp_result(m, fault):
    def submit(row):
        result = bundle_reply(m, row)
        if fault == "binding":
            result["plan"]["request_binding"] = "0" * 64
        elif fault == "scope":
            result["direction_check"] = "agree"
        elif fault == "timer":
            result["review_ms"] = float("nan")
        elif fault == "channel":
            result["paired_contacts"] = True
        elif fault == "stale":
            result["record"] = "0" * 64
        elif fault == "mutation":
            row["snapshot"]["devices"].pop()
            result["record"] = m.sha(m.encoded(row))
        elif fault == "extra":
            result["actor"] = "test"
        elif fault == "executed":
            result["plan"]["executed"] = True
        elif fault == "missing":
            result["plan"]["preserve"] = []
        elif fault == "version":
            result["trial"] = m.channel.alternative.VERSION
        return result

    with pytest.raises(ValueError):
        m.propose_bundle(TEXT, NAMES, submit)


def test_bundle_does_not_score_a_mismatched_pair(m):
    with pytest.raises(ValueError, match="different_preview_targets"):
        m.propose_bundle(TEXT, NAMES[::-1], lambda _: pytest.fail("called"))


@pytest.mark.parametrize("time_text", ["亮15秒再关", "须在45秒内亮", "等三秒再开"])
def test_unrepresented_time_gets_a_bound_decline_instead_of_a_broken_socket(m, time_text):
    import home_base_preview_wire as wire

    from ldm.mentor import counted_client, web

    text = f"灯带1{time_text}，灯带2不变"
    captured = []

    def submit(row):
        answer = bundle_reply(m, row)
        answer["plan"]["request_binding"] = m.channel.turn.binding(m.ROOM, text)
        captured.append(row["text"])
        return answer

    def unused(*args):
        pytest.fail("must not infer a replacement goal")

    def propose(raw, names):
        return m.propose_bundle(raw, names, submit)

    result = wire.reviewed(text, m.ROOM, propose, unused, unused, allow_handoff=True)
    assert counted_client.assess(text, result, unused) == result
    assert captured == [text]
    assert result["计划"] is None and result["结果"] == "invalid_amount"
    assert "未能核对时长或亮度值" in web.render(result)


@pytest.mark.parametrize("count", [3, 4])
def test_larger_room_plan_stops_at_pair_boundary_without_a_spurious_outage(m, count):
    import home_base_preview_wire as wire

    from ldm.mentor import counted_client, web

    text = "灯带1保持，20秒后关灯带2，另外都打开"

    def submit(row):
        ans = bundle_reply(m, row)
        ans["plan"].update(
            steps=[dict(device="灯带2", operation="off")]
            + [dict(device=n, operation="on") for n in ("筒灯", "射灯")[: count - 2]],
            preserve=["灯带1"],
        )
        return ans

    def unused(*args):
        pytest.fail("cannot reduce a larger plan or infer new targets")

    def propose(raw, names):
        return m.propose_bundle(raw, names, submit, timing_score=unused)

    result = wire.reviewed(text, m.ROOM, propose, unused, unused, allow_handoff=True)
    assert counted_client.assess(text, result, unused) == result
    assert result["计划"] is None and result["结果"] == "unverified_lamp_scope"
    assert "可能会漏掉其他灯" in web.render(result)


@pytest.mark.parametrize("device", ["灯带1", "灯带2", "未登记灯", None])
def test_bad_extra_target_is_not_a_verified_scope_decline(m, device):
    def submit(row):
        ans = bundle_reply(m, row)
        ans["plan"]["steps"].append(dict(device=device, operation="off"))
        return ans

    with pytest.raises(ValueError, match="incomplete_pair"):
        m.propose_bundle(TEXT, NAMES, submit)


@pytest.mark.parametrize("reason", ["invalid_amount", "unverified_lamp_scope"])
def test_decline_does_not_admit_extra_fields(m, reason):
    import home_base_preview_wire as wire

    def propose(*args):
        return {"declined": reason, "steps": [["灯带1", "on", None]]}

    result = wire.reviewed(TEXT, m.ROOM, propose, None, None, allow_handoff=True)
    assert result["计划"] is None and result["结果"] == "local_failed"


@pytest.mark.parametrize("route", ["mentor", "stop"])
def test_bundle_cannot_send_immediate_goals_on_a_decline(m, route):
    expected = {"route": "mentor"} if route == "mentor" else None
    assert m.propose_bundle(TEXT, NAMES, lambda row: bundle_reply(m, row, route=route)) == expected


def test_bundle_has_a_separate_socket_and_worker_selection(m, monkeypatch, tmp_path):
    import sys

    import home_base_bundle as bundle
    import home_base_preview_worker as worker

    pin = "0" * 64
    key = m.bundle_identity(pin)
    assert len(key) == 64 and key not in (pin, m.identity(pin, pin), m.bundle_identity("1" * 64))
    with pytest.raises(ValueError):
        m.bundle_identity("invalid")
    inputs = [
        "worker",
        "--directory",
        str(tmp_path),
        "--model",
        "base",
        "--digest",
        pin,
        "--requests",
        "2",
        "--seconds",
        "4",
        "--bundle",
        "planner",
    ]
    for extra in (["--kit", "other"], ["--referee", "extra", "--referee-sha256", pin]):
        monkeypatch.setattr(sys, "argv", inputs + extra)
        with pytest.raises(SystemExit) as caught:
            worker.main()
        assert caught.value.code == 2

    def load(model, path, digest):
        assert (model, path, digest) == (Path("base"), Path("planner"), pin)
        return lambda row: bundle_reply(m, row)

    seen = []

    def serve(folder, kit, room, propose, **kw):
        assert (folder, kit, room, kw) == (tmp_path, key, m.ROOM, {"seconds": 4, "requests": 2})
        seen.append(propose(TEXT, NAMES))

    monkeypatch.setattr(sys, "argv", inputs)
    monkeypatch.setattr(bundle, "load", load)
    monkeypatch.setattr(worker, "serve", serve)
    monkeypatch.setattr(worker.os, "umask", lambda value: 0)
    import torch

    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(name, "0")
    worker.main()
    assert seen == [[["灯带1", "on", None], ["灯带2", "preserve", None]]]


@pytest.mark.parametrize(
    "utterance",
    ["灯带1请过九秒再开，灯带2照旧", "等60秒开灯带1，灯带2原样", "半分钟后打开灯带1，灯带2不用调"],
)
@pytest.mark.parametrize(
    "route,role,forward",
    [
        ("defer", "wait", True),
        ("hold", "wait", False),
        ("named_now", "wait", False),
        ("defer", "deadline", False),
        ("defer", "lasting", False),
        ("defer", "other", False),
    ],
)
def test_timing_question_can_only_propose_an_empty_handoff(m, utterance, route, role, forward):
    seen = []

    def score(rows):
        seen.append(rows)
        assert len(rows) == 2 and all(s["用户原话"] == utterance for s, _ in rows)
        assert all(set(s) == {"房间", "用户原话", "点名对象"} for s, _ in rows)
        assert rows[0][1]["question"] == m._TIMING and rows[1][1]["question"] == m._WHEN
        votes = m.channel.turn.questions(m.ROOM, utterance)[-1]["codes"], list(m._ROLES)
        return [
            [float(code == pick) for code in options]
            for options, pick in zip(votes, (route, role), strict=True)
        ], 1

    action = m.propose_bundle(utterance, NAMES, lambda row: bundle_reply(m, row), timing_score=score)
    assert len(seen) == 1
    assert action == ({"route": "mentor"} if forward else {"declined": "invalid_amount"})


@pytest.mark.parametrize("route", ["mentor", "stop", "read"])
def test_time_review_respects_prior_non_power_results(m, route):
    text = "灯带1等一会儿，过15秒开，灯带2不动"

    def submit(row):
        response = bundle_reply(m, row, route=route)
        if route == "read":
            response["plan"]["steps"] = [{"device": n, "operation": "status"} for n in NAMES]
        return response

    result = m.propose_bundle(text, NAMES, submit, timing_score=lambda _: pytest.fail("unexpected recheck"))
    assert result == ({"route": "mentor"} if route == "mentor" else None)


@pytest.mark.parametrize(
    "phrase",
    [
        "",
        "过一小时",
        "过24小时又9秒",
        "等15秒再等30秒",
        "每10分钟过3秒",
        "过零秒",
        "等99999秒",
        "调到35%并在20秒后",
        "过十秒再改两次，约5点",
    ],
)
def test_time_choice_is_limited_to_a_single_bound_duration(m, phrase):
    text = f"{phrase}开灯带1，灯带2不动"

    def forbidden(rows):
        pytest.fail("not a single bound duration")

    def submit(row):
        return bundle_reply(m, row)

    assert m.propose_bundle(text, NAMES, submit, timing_score=forbidden) == m.propose_bundle(
        text, NAMES, submit
    )


@pytest.mark.parametrize(
    "fault", ["tie", "changed", "malformed", "unbound", "missing", "wrong_name", "status"]
)
def test_timing_never_supplies_an_action_when_checks_fail(m, fault):
    text = "等20秒开灯带1，灯带2不动"

    def submit(row):
        result = bundle_reply(m, row)
        plan = result["plan"]
        if fault == "missing":
            plan["preserve"] = []
        elif fault == "unbound":
            plan["request_binding"] = "0" * 64
        elif fault == "wrong_name":
            plan["preserve"] = ["射灯"]
        elif fault == "status":
            plan["executed"] = True
        return result

    def score(rows):
        if fault == "changed":
            rows[1][0]["用户原话"] = "edited"
        elif fault == "malformed":
            return [[1], [1]], 1
        elif fault != "tie":
            pytest.fail("invalid plan sent to timing review")
        return [[0.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.0, 0.0]], 1

    if fault == "tie":
        assert m.propose_bundle(text, NAMES, submit, timing_score=score) == {"declined": "invalid_amount"}
    else:
        with pytest.raises(ValueError):
            m.propose_bundle(text, NAMES, submit, timing_score=score)


def test_timing_model_and_socket_are_selected_locally(m, monkeypatch, tmp_path):
    import sys

    import home_base_bundle as bundle
    import home_base_preview_worker as worker

    pin = "a" * 64
    base = [
        "worker",
        "--model",
        "model",
        "--digest",
        pin,
        "--directory",
        str(tmp_path),
        "--requests",
        "1",
        "--seconds",
        "3",
        "--time-review",
    ]
    monkeypatch.setattr(sys, "argv", base + ["--kit", "kit"])
    with pytest.raises(SystemExit):
        worker.main()
    assert m.timing_identity(pin) != m.bundle_identity(pin)
    monkeypatch.setattr(sys, "argv", base + ["--bundle", "bundle"])
    monkeypatch.setattr(worker.os, "umask", lambda _: None)
    import torch

    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(name, "0")
    seen = []
    marker = object()

    def checked(model, path, key):
        assert model == Path("model") and path == Path("bundle") and key == pin
        seen.append("bound")
        return {}, marker, {}

    def runtime(model, path, receipt):
        assert receipt is marker and path == Path("bundle/core/adapter")
        seen.append("loaded")
        return lambda rows: ([[0.0, 0.0, 0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]], 1)

    monkeypatch.setattr(bundle, "_checked", checked)
    monkeypatch.setattr(bundle.contact.base.replay, "runtime", runtime)
    monkeypatch.setattr(bundle.contact.preview, "build", lambda score: lambda row: bundle_reply(m, row))

    def serve(directory, key, room, propose, **kwargs):
        assert key == m.timing_identity(pin) and room is m.ROOM
        assert propose("等20秒开灯带1，灯带2不动", NAMES) == {"route": "mentor"}
        seen.append("routed")

    monkeypatch.setattr(worker, "serve", serve)
    worker.main()
    assert seen == ["bound", "loaded", "routed"]
