"""Match a stored, typed one-shot plan to a MossWork scheduled agent turn.

The host supplies the original record independently of the incoming message.
This checks consistency only. It never grants device rights, schedules a job,
reconstructs an action from prose or contacts an endpoint.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from ldm.mentor.privacy import _unique_object


def _check(value):
    if not value:
        raise ValueError("unmatched_delay_delivery")


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True, repr=False)
class Reservation:
    key: str
    user: int
    agent: str
    session: str
    thread: str
    start: datetime
    seconds: int
    target: str
    power: bool
    preserve: tuple[str, ...]
    source: str

    def __post_init__(self):
        _check(type(self.key) is str and re.fullmatch("[0-9a-f]{32}", self.key))
        _check(type(self.source) is str and re.fullmatch("[0-9a-f]{64}", self.source))
        _check(type(self.user) is int and self.user > 0)
        _check(type(self.start) is datetime and self.start.utcoffset() == timedelta(0))
        _check(type(self.seconds) is int and 1 <= self.seconds <= 86400 and type(self.power) is bool)
        _check(self.start.replace(tzinfo=None) <= datetime.max - timedelta(seconds=self.seconds))
        _check(type(self.preserve) is tuple and len(self.preserve) <= 1 and self.target not in self.preserve)
        for label in (self.agent, self.session, self.thread, self.target, *self.preserve):
            _check(type(label) is str and label.strip() and label.isprintable())

    @property
    def due(self):
        return (self.start + timedelta(seconds=self.seconds)).isoformat()

    @property
    def binding(self):
        fields = [
            "home.single-delay.v1",
            self.key,
            self.user,
            self.agent,
            self.session,
            self.thread,
            self.start.isoformat(),
            self.seconds,
            self.target,
            self.power,
            self.preserve,
            self.source,
        ]
        return hashlib.sha256(_json(fields).encode()).hexdigest()

    def spec(self):
        """No user instruction or device name is passed through the cron prompt."""
        return dict(
            user_id=self.user,
            agent_id=self.agent,
            session_key=self.session,
            cron_id=self.key,
            name="住宅延时开关",
            trigger="date:" + self.due,
            prompt="home-delay:" + self.binding,
            fresh_thread=False,
            model=None,
            mcp_servers=[],
            task_type="agent",
        )

    def verify_job(self, current):
        """Require an enabled, one-shot row for this exact reservation."""
        _check(current is not None)
        _check(current.enabled == 1 and current.fresh_thread == 0 and current.credential_binding_ids == [])
        for field, value in self.spec().items():
            if field != "fresh_thread":
                _check(_json(getattr(current, field)) == _json(value))

    def verify(self, *, run, scheduled, current, request, now, grace):
        """Check the active execution, its durable schedule and the current cron row.

        Call inside the session lock after the worker has been admitted. The
        host must also fence its operation and recheck current site policy.
        """
        _check(type(now) is datetime and now.utcoffset() == timedelta(0))
        _check(type(grace) is timedelta and timedelta(0) <= grace <= timedelta(seconds=60))
        _check(timedelta(0) <= now - datetime.fromisoformat(self.due) <= grace)
        _check(type(run) is dict and type(scheduled) is dict and current is not None)
        _check(type(run.get("token")) is int and run["token"] > 0)
        _check(type(scheduled.get("token")) is int)
        for field in ("run_id", "node_id", "incarnation", "request_json"):
            _check(type(run.get(field)) is str and run[field])
        for field in ("run_id", "node_id", "incarnation", "token", "request_json"):
            _check(run.get(field) is not None and scheduled.get(field) == run[field])
        for row in (run, scheduled):
            _check(
                row.get("operation") == "cron"
                and row.get("state") == "running"
                and row.get("request_key") == self.key + ":" + self.due
                and type(row.get("user_id")) is int
                and row["user_id"] == self.user
                and row.get("agent_id") == self.agent
                and row.get("thread_id") == self.thread
            )
        self.verify_job(current)
        spec = self.spec()
        command = dict(spec)
        command.pop("trigger")
        command["cron_name"] = command.pop("name")
        payload = json.loads(run["request_json"], object_pairs_hook=_unique_object)
        _check(_json(payload) == _json(dict(mode="cron", command=dict(command, scheduled_at=self.due))))
        _check(type(request) is dict and request.get("source") == "dashboard")
        _check(request.get("agent_id") == self.agent and request.get("thread_id") == self.thread)
        _check(
            request.get("user") == str(self.user)
            and not request.get("mcp_servers")
            and not request.get("model")
        )
        _check(type(request.get("configurable")) is dict)
        _check(request.get("configurable", {}).get("session_key") == self.session)
        _check(request.get("messages") == [{"role": "user", "content": spec["prompt"]}])
