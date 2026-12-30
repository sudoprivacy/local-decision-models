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


def test_invalid_amount_does_not_admit_extra_fields(m):
    import home_base_preview_wire as wire

    def propose(*args):
        return {"declined": "invalid_amount", "steps": [["灯带1", "on", None]]}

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
