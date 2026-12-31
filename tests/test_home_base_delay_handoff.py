"""Synthetic paired reviews and room packets, without scheduler or network."""

from copy import deepcopy
from dataclasses import replace

import pytest
from test_home_base_delay_local import api as api
from test_home_base_delay_local import source as source
from test_home_base_delay_semantics import sem as sem
from test_office_base_delay_replay import sample as sample


@pytest.fixture
def handoff(sample):
    import home_base_delay_handoff as lab

    _, cases, rows, config, compare = sample
    opts = dict(kit="2" * 64, checkpoint=config["candidate"], source=config["source"])
    return lab, config["catalog"], opts, cases[0], rows[0], compare


def exchange(lab, cfg, text, route="mentor"):
    plan = dict(
        schema="home.turn.experiment.v1",
        request_binding="1" * 64,
        route=route,
        steps=[],
        preserve=[],
        mode="advice",
        inference_ms=13,
        executed=False,
    )
    if route in ("write", "read"):
        plan["steps"].append(dict(device="筒灯", operation="on" if route == "write" else "status"))
    req = lab.room.packet(
        cfg["kit"], cfg["source"].catalog_pin, text, registered_names=True, lamp_sets=True, room_options=True
    )
    ans = dict(
        schema=req["schema"],
        plan=plan,
        binding=lab.room.wire.digest([req, plan, 16, 1, 0]),
        batches=1,
        scope_batches=0,
        scheduled=False,
        cloud=False,
        planner_ms=16,
    )
    return req, lab.room.unpack(req, ans)


def test_only_delay_candidate_for_same_source(handoff):
    lab, path, cfg, case, row, compare = handoff
    calls = []

    def invoke(text):
        calls.append(text)
        return compare(text)

    run = lab.bind(path, compare=invoke, **cfg)
    req, res = exchange(lab, cfg, case["text"])
    prior = deepcopy((req, res))
    answer = run(req, res)
    assert calls == [case["text"]] and prior == (req, res)
    assert answer["proposal"] == case["expected"]
    assert answer["room_binding"] == res["binding"]
    assert answer["delay_binding"] == row[5]["request_binding"]
    assert (
        answer["mode"] == "advice" and answer["executed"] is answer["scheduled"] is answer["cloud"] is False
    )
    assert run(*exchange(lab, cfg, case["text"]))["binding"] != answer["binding"]


@pytest.mark.parametrize("route", ["stop", "inventory", "write", "read"])
def test_local_answer_never_requests_second_score(handoff, route):
    lab, path, cfg, case, *_ = handoff
    run = lab.bind(path, compare=lambda _: pytest.fail("unexpected scoring"), **cfg)
    assert run(*exchange(lab, cfg, case["text"], route)) is None


@pytest.mark.parametrize(
    "text", ["请设计一个场景", "打开筒灯", "十秒后关掉门口面板", "等十秒开筒灯，再过十秒关闭射灯"]
)
def test_only_single_delay_with_bound_lamps(handoff, text):
    lab, path, cfg, *_ = handoff
    run = lab.bind(path, compare=lambda _: pytest.fail("unexpected scoring"), **cfg)
    assert run(*exchange(lab, cfg, text)) is None


@pytest.mark.parametrize(
    "edit",
    ["text", "room", "weights", "model", "candidate", "request", "executed", "scheduled", "cloud", "changed"],
)
def test_cannot_join_mismatched_receipts(handoff, edit):
    lab, path, cfg, case, row, _ = handoff
    req, res = exchange(lab, cfg, case["text"])
    raw, before, after = row[2], row[4], row[5]
    if edit == "text":
        req, res = exchange(lab, cfg, "二十秒后开筒灯，射灯保持")
    elif edit == "room":
        cfg["source"] = replace(cfg["source"], catalog_pin="a" * 64)
    elif edit == "weights":
        cfg["checkpoint"] = ("a" * 64, "b" * 64)
    elif edit == "model":
        cfg["kit"] = "c" * 64
    elif edit == "candidate":
        after["proposals"]["agree"]["steps"][0]["seconds"] = 20
    elif edit == "request":
        req["text"] += "。"
    elif edit != "changed":
        after[edit] = True

    def invoke(_):
        if edit == "changed":
            path.write_bytes(b"{}")
        return raw, before, after

    with pytest.raises(ValueError):
        lab.bind(path, compare=invoke, **cfg)(req, res)


def test_declined_candidate_cannot_fall_back(handoff):
    lab, path, cfg, case, row, _ = handoff
    raw, before, after = row[2], row[4], row[5]
    assert before["proposals"]["agree"]["steps"]
    stopped = {key: dict(route="decline", steps=[], preserve=[]) for key in after["proposals"]}
    after.update(proposals=stopped, review="repeat")
    after["request_binding"] = lab.sha(
        lab.encoded(
            [lab.audit.semantic.SCHEMA, raw["request_binding"], *cfg["checkpoint"], "repeat", stopped]
        )
    )
    run = lab.bind(path, compare=lambda _: (raw, before, after), **cfg)
    assert run(*exchange(lab, cfg, case["text"])) is None
