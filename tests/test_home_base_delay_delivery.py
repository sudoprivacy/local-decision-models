"""Cross-check typed delays using the same shape as a queued MossWork cron turn."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest


def sample_plan(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_base_delay_delivery import Reservation

    return Reservation(
        "a" * 32,
        1,
        "expert",
        "dashboard:demo",
        "thread",
        datetime(2026, 12, 31, 23, 59, 58, 123456, tzinfo=UTC),
        5,
        "灯带",
        False,
        ("筒灯",),
        "b" * 64,
    )


@pytest.fixture
def plan(monkeypatch):
    return sample_plan(monkeypatch)


@pytest.fixture
def inputs(plan):
    spec = plan.spec()
    row = SimpleNamespace(**dict(spec, fresh_thread=0, enabled=1, credential_binding_ids=[]))
    command = dict(spec)
    del command["trigger"]
    command["cron_name"] = command.pop("name")
    command["scheduled_at"] = plan.due
    run = dict(
        run_id="run",
        node_id="host",
        incarnation="boot",
        token=1,
        operation="cron",
        state="running",
        user_id=plan.user,
        agent_id=plan.agent,
        thread_id=plan.thread,
        request_key=plan.key + ":" + plan.due,
        request_json=json.dumps(dict(mode="cron", command=command)),
    )
    request = dict(
        source="dashboard",
        agent_id=plan.agent,
        thread_id=plan.thread,
        user=str(plan.user),
        configurable=dict(session_key=plan.session),
        messages=[dict(role="user", content=row.prompt)],
    )
    return dict(
        current=row,
        request=request,
        run=run,
        scheduled=run.copy(),
        now=plan.start + timedelta(seconds=5),
        grace=timedelta(seconds=3),
    )


def test_matches_exact_due_time_without_leaking_action(plan, inputs):
    assert plan.due == "2027-01-01T00:00:03.123456+00:00"
    assert plan.spec()["prompt"] == "home-delay:" + plan.binding
    assert all(name not in repr(plan.spec()) for name in ("灯带", "筒灯"))
    assert plan.verify(**inputs) is None
    inputs["now"] += inputs["grace"]
    assert plan.verify(**inputs) is None


@pytest.mark.parametrize(
    "change",
    [
        dict(seconds=0),
        dict(seconds=True),
        dict(seconds=86401),
        dict(power=1),
        dict(target=" "),
        dict(preserve=("灯带",)),
        dict(preserve=["筒灯"]),
        dict(preserve=("筒灯", "门灯")),
        dict(user=True),
        dict(key="other"),
        dict(start=datetime(2026, 12, 31)),
        dict(source="a" * 63),
    ],
)
def test_typed_input(plan, change):
    with pytest.raises(ValueError):
        replace(plan, **change)


@pytest.mark.parametrize(
    "change",
    [
        dict(seconds=6),
        dict(power=True),
        dict(target="灯带2"),
        dict(preserve=()),
        dict(source="c" * 64),
        dict(key="c" * 32),
        dict(agent="other"),
        dict(user=2),
        dict(thread="next"),
        dict(session="dm"),
    ],
)
def test_original_record_is_independent(plan, inputs, change):
    other = replace(plan, **change)
    assert other.binding != plan.binding
    with pytest.raises(ValueError):
        other.verify(**inputs)


@pytest.mark.parametrize(
    ("which", "field", "value"),
    [
        ("current", "enabled", 0),
        ("current", "fresh_thread", 1),
        ("current", "credential_binding_ids", ["extra"]),
        ("current", "prompt", "other"),
        ("current", "task_type", "text"),
        ("current", "trigger", "interval:2"),
        ("current", "mcp_servers", ["tool"]),
        ("current", "session_key", "dm"),
        ("run", "operation", "chat"),
        ("run", "user_id", True),
        ("run", "state", "cancel_requested"),
        ("run", "request_key", "manual"),
        ("run", "thread_id", "new"),
        ("run", "agent_id", "other"),
        ("scheduled", "state", "unknown"),
        ("scheduled", "run_id", "reused"),
        ("scheduled", "token", 2),
        ("scheduled", "node_id", "other"),
        ("scheduled", "incarnation", "other"),
        ("request", "source", "other"),
        ("request", "model", "override"),
        ("request", "configurable", None),
        ("scheduled", "token", True),
        ("request", "user", "other"),
        ("request", "thread_id", "other"),
        ("request", "mcp_servers", ["tool"]),
        ("request", "configurable", dict(session_key="other")),
        ("request", "messages", [dict(role="user", content="开灯")]),
    ],
)
def test_matching_prompt_cannot_override_changed_context(plan, inputs, which, field, value):
    if which == "current":
        setattr(inputs[which], field, value)
    else:
        inputs[which][field] = value
    with pytest.raises(ValueError):
        plan.verify(**inputs)


@pytest.mark.parametrize(
    "field,value",
    [
        ("scheduled_at", "manual:1"),
        ("scheduled_at", None),
        ("user_id", True),
        ("fresh_thread", 0),
        ("model", "override"),
        ("cron_id", "other"),
        ("prompt", "copied"),
        ("mcp_servers", ["tool"]),
    ],
)
def test_submitted_envelope_is_bound(plan, inputs, field, value):
    body = json.loads(inputs["run"]["request_json"])
    body["command"][field] = value
    for name in ("run", "scheduled"):
        inputs[name]["request_json"] = json.dumps(body)
    with pytest.raises(ValueError):
        plan.verify(**inputs)


@pytest.mark.parametrize("missing", ["current", "run", "scheduled"])
def test_no_matching_schedule(plan, inputs, missing):
    inputs[missing] = None
    with pytest.raises(ValueError):
        plan.verify(**inputs)


@pytest.mark.parametrize("delta", [-0.000001, 3.000001])
def test_delivery_window(plan, inputs, delta):
    inputs["now"] += timedelta(seconds=delta)
    with pytest.raises(ValueError):
        plan.verify(**inputs)
