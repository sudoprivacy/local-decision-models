"""Try competing deliveries, interrupted enrollment and cancellation in a private SQLite file."""

import asyncio
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
from test_home_base_delay_delivery import inputs as inputs
from test_home_base_delay_delivery import sample_plan


@pytest.fixture
def plan(monkeypatch):
    return replace(sample_plan(monkeypatch), start=datetime.now(UTC) - timedelta(seconds=8))


@pytest.fixture
def journal(tmp_path, plan):
    from home_base_delay_journal import Journal

    store = Journal(tmp_path / "test plan #1.db")
    store.initialize()
    store.stage(plan)
    return store


@pytest.fixture
def args(inputs):
    return dict(
        run=inputs["run"],
        current=lambda: inputs["current"],
        scheduled=lambda: inputs["scheduled"],
        request=inputs["request"],
        grace=timedelta(seconds=60),
    )


def reopen(journal):
    return type(journal)(journal.path)


def test_create_and_recover_only_a_matching_cron(journal, plan, inputs, args):
    row = inputs["current"]
    with pytest.raises(FileExistsError):
        journal.initialize()
    with pytest.raises(ValueError, match="inactive_reservation"):
        reopen(journal).recover(row)
    assert journal.claim(plan, **args) is False
    with pytest.raises(ValueError, match="unknown_reservation"):
        journal.inspect("0" * 32)
    with pytest.raises(ValueError):
        journal.arm(plan, None)
    row.enabled = 0
    with pytest.raises(ValueError):
        journal.arm(plan, row)
    row.enabled = 1
    reopen(journal).arm(plan, row)
    assert reopen(journal).recover(row) == plan
    row.prompt += "x"
    with pytest.raises(ValueError):
        journal.recover(row)
    with pytest.raises(ValueError, match="reservation_key_in_use"):
        journal.stage(replace(plan, power=not plan.power))
    row.prompt = plan.spec()["prompt"]
    assert journal.recover(row) == plan


@pytest.mark.parametrize("arm", [True, False])
def test_cancellation_survives_before_or_after_cron_create(journal, plan, args, arm):
    row = args["current"]()
    if arm:
        journal.arm(plan, row)
    assert journal.cancel(plan) and reopen(journal).cancel(plan)
    assert journal.inspect(plan.key) == (plan, "cancelled")
    for op in (lambda: journal.arm(plan, row), lambda: journal.recover(row)):
        with pytest.raises(ValueError, match="inactive_reservation"):
            op()
    assert not reopen(journal).claim(plan, **args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("target", "射灯"),
        ("power", True),
        ("preserve", ()),
        ("session", "two"),
        ("thread", "next"),
        ("agent", "replacement"),
        ("user", 2),
        ("seconds", 8),
        ("source", "6" * 64),
    ],
)
def test_stale_or_changed_owner_cannot_modify_record(journal, plan, field, value, args):
    other = replace(plan, **{field: value})
    for op in (
        lambda: journal.arm(other, args["current"]()),
        lambda: journal.cancel(other),
        lambda: journal.claim(other, **args),
        lambda: journal.confirm(other, args["run"]),
    ):
        with pytest.raises(ValueError, match="changed_reservation"):
            op()
    assert journal.inspect(plan.key) == (plan, "staged")


@pytest.mark.parametrize("change", ["grace", "current", "scheduled", "request", "run"])
def test_failure_while_claiming_does_not_leak_a_write(journal, plan, args, change):
    journal.arm(plan, args["current"]())
    bad = dict(args)
    bad[change] = {
        "grace": timedelta(),
        "current": lambda: None,
        "scheduled": lambda: dict(args["run"], token=2),
        "request": dict(args["request"], user="2"),
        "run": dict(args["run"], state="cancel_requested"),
    }[change]
    with pytest.raises(ValueError):
        journal.claim(plan, **bad)
    assert journal.inspect(plan.key) == (plan, "armed")
    assert journal.cancel(plan)


@pytest.mark.parametrize("op", ["cancel", "claim"])
def test_concurrent_independent_clients_have_one_winner(journal, plan, args, op):
    journal.arm(plan, args["current"]())
    gate = Barrier(2, timeout=10)

    def race(claiming):
        store = reopen(journal)
        gate.wait()
        return store.claim(plan, **args) if claiming else store.cancel(plan)

    with ThreadPoolExecutor(max_workers=2) as pool:
        one, two = pool.map(race, (True, op == "claim"))
    assert one + two == 1
    stage = "attempted" if one or op == "claim" else "cancelled"
    assert reopen(journal).inspect(plan.key) == (plan, stage)
    assert not reopen(journal).claim(plan, **args)
    assert journal.cancel(plan) == (stage == "cancelled")


@pytest.mark.parametrize(
    "field,value", [("run_id", "other"), ("node_id", "remote"), ("token", 2), ("incarnation", "restart")]
)
def test_only_winning_fence_can_record_readback(journal, plan, args, field, value):
    journal.arm(plan, args["current"]())
    assert journal.claim(plan, **args)
    with pytest.raises(ValueError, match="wrong_reservation_attempt"):
        journal.confirm(plan, dict(args["run"], **{field: value}))
    assert journal.inspect(plan.key) == (plan, "attempted")
    reopen(journal).confirm(plan, args["run"])
    assert journal.inspect(plan.key) == (plan, "verified")
    for action in (lambda: journal.arm(plan, args["current"]()), lambda: journal.confirm(plan, args["run"])):
        with pytest.raises(ValueError):
            action()
    assert not journal.claim(plan, **args) and not journal.cancel(plan)


@pytest.mark.parametrize(
    "payload", ["{}", "[]", "{", '{"a":0,"a":0}', "wrong_binding", "changed_start", "unknown_field"]
)
def test_inconsistent_storage_fails_closed(journal, plan, args, payload):
    journal.arm(plan, args["current"]())
    with closing(sqlite3.connect(journal.path)) as db, db:
        if payload == "wrong_binding":
            db.execute("UPDATE delay SET binding=?", ("d" * 64,))
        else:
            if payload in ("changed_start", "unknown_field"):
                record = json.loads(db.execute("SELECT payload FROM delay").fetchone()[0])
                record["start" if payload == "changed_start" else "new"] = "2027-01-02T03:00:00+00:00"
                payload = json.dumps(record)
            db.execute("UPDATE delay SET payload=?", (payload,))
    with pytest.raises(ValueError, match="invalid_reservation_record"):
        reopen(journal).recover(args["current"]())
    with pytest.raises(ValueError, match="invalid_reservation_record"):
        journal.claim(plan, **args)


def test_missing_journal_does_not_create_replacement(journal, tmp_path):
    absent = type(journal)(tmp_path / "missing")
    with pytest.raises(ValueError, match="missing_reservation_journal"):
        absent.inspect("0" * 32)
    assert not absent.path.exists()
    with pytest.raises(ValueError, match="outside_git"):
        type(journal)(Path(__file__).parent / "must-not-create.db")


class _BootManager:
    def __init__(self, *rows):
        self.rows = {row.cron_id: row for row in rows}
        self.calls = []
        self.interrupt = False

    def get(self, key):
        return self.rows.get(key)

    async def update(self, key, *, enabled):
        self.calls.append((key, enabled))
        if self.interrupt:
            raise OSError("interrupted_test_cleanup")
        self.rows[key].enabled = enabled


def test_boot_cleanup_survives_interruption_without_touching_newer_tasks(journal, plan, args):
    live = args["current"]()
    journal.arm(plan, live)
    old = replace(plan, key="8" * 32, start=plan.start - timedelta(minutes=2))
    row = SimpleNamespace(**dict(old.spec(), fresh_thread=0, enabled=1, credential_binding_ids=[]))
    journal.stage(old)
    journal.arm(old, row)
    other = SimpleNamespace(cron_id="another", enabled=1)
    manager = _BootManager(row, live, other)
    keys = (plan.key, old.key, "missing")
    manager.interrupt = True
    with pytest.raises(OSError, match="interrupted_test_cleanup"):
        asyncio.run(journal.reconcile(manager, keys))
    assert row.enabled and reopen(journal).inspect(old.key) == (old, "expired")
    assert not journal.cancel(old) and not journal.claim(old, **args)
    manager.interrupt = False
    assert asyncio.run(reopen(journal).reconcile(manager, keys)) == {old.key: "expired"}
    assert asyncio.run(reopen(journal).reconcile(manager, keys)) == {}
    assert manager.calls == [(old.key, 0), (old.key, 0)]
    assert row.enabled == 0 and other.enabled == live.enabled == 1
    assert journal.recover(live) == plan


@pytest.mark.parametrize("phase", ["staged", "attempted", "verified", "cancelled"])
def test_boot_never_rearms_an_inactive_record(journal, plan, args, phase):
    row = args["current"]()
    if phase != "staged":
        journal.arm(plan, row)
    if phase in ("attempted", "verified"):
        assert journal.claim(plan, **args)
    if phase == "verified":
        journal.confirm(plan, args["run"])
    if phase == "cancelled":
        assert journal.cancel(plan)
    manager = _BootManager(row)
    assert asyncio.run(journal.reconcile(manager, [plan.key])) == {plan.key: phase}
    assert journal.inspect(plan.key) == (plan, phase)
    assert row.enabled == 0 and not journal.claim(plan, **args)


def test_boot_never_disables_a_replaced_job(journal, plan, args):
    row = args["current"]()
    assert journal.cancel(plan)
    row.agent_id = "replacement"
    manager = _BootManager(row)
    with pytest.raises(ValueError, match="unmatched_delay_delivery"):
        asyncio.run(journal.reconcile(manager, [plan.key]))
    assert row.enabled and manager.calls == []


def test_abrupt_child_exit_after_attempt_is_not_retried(journal, plan, inputs, args):
    journal.arm(plan, inputs["current"])
    source = """
import json, sys, os
from types import SimpleNamespace
from pathlib import Path
from datetime import timedelta
sys.path[:0]=sys.argv[1:3]
from home_base_delay_journal import Journal
store=Journal(Path(sys.argv[3]))
inputs=json.load(sys.stdin)
row=SimpleNamespace(**inputs["current"])
plan=store.recover(row)
ok=store.claim(plan,run=inputs["run"],request=inputs["request"],current=lambda:row,
               scheduled=lambda:inputs["scheduled"],grace=timedelta(seconds=60))
os._exit(23 if ok else 24)
"""
    root = Path(__file__).resolve().parents[1]
    payload = dict(
        current=vars(inputs["current"]),
        run=inputs["run"],
        scheduled=inputs["scheduled"],
        request=inputs["request"],
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", source, str(root / "scripts"), str(root / "src"), str(journal.path)],
        input=json.dumps(payload).encode(),
        timeout=20,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=False,
    )
    assert result.returncode == 23
    assert reopen(journal).inspect(plan.key) == (plan, "attempted")
    assert not journal.claim(plan, **args) and not journal.cancel(plan)
    with pytest.raises(ValueError, match="inactive_reservation"):
        reopen(journal).recover(inputs["current"])
