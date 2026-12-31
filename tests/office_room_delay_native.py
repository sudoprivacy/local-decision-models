"""Opt-in rehearsal of typed delay proposals with a disposable MossWork scheduler.

There is no connection to a running instance. The only delivery sink is an
owned loopback fixture. The lab requires an independently pinned expectation
file and never interprets the text of the displayed plan as an instruction.
"""

import argparse
import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from types import SimpleNamespace

from home_base_lamp_rehearsal import _LampFixture, _read, _transition
from octop.config import MossworkConfig
from octop.infra.cron.manager import CronManager
from octop.infra.db.migrate import run_migrations
from octop.infra.db.pool import SqlitePool
from octop.infra.db.services import build_shared_services
from octop.infra.gateway.threads import ThreadRegistry
from octop.infra.utils.paths import PathLayout
from octop.infra.utils.ulid import new_ulid
from office_room_delay_evidence import _pinned, _require, verified

from ldm.mentor.nine_wire import LAMPS


class _Sink:
    """A test double for delivery, never for scheduling or persistence."""

    def __init__(self, agent_id, uid, session):
        self.agent_id, self.uid, self.session = agent_id, uid, session
        self.fired = asyncio.Event()
        self.claimed = False
        self.attempts = 0

    async def deliver(self, cmd):
        self.attempts += 1
        arrived = datetime.now(UTC)
        elapsed = monotonic_ns() - self.start
        _require(
            cmd.agent_id == self.agent_id and cmd.user_id == self.uid and cmd.session_key == self.session
        )
        _require(cmd.cron_id == self.trial.key and cmd.prompt == self.token and not cmd.mcp_servers)
        _require(datetime.fromisoformat(cmd.scheduled_at) == self.due and arrived >= self.due)
        if self.claimed:
            raise ValueError("duplicate_fire")
        self.claimed = True
        self.command = cmd
        self.lag_ms = (arrived - self.due).total_seconds() * 1000
        self.elapsed_ms = elapsed / 1_000_000
        # A date job can be rehydrated by a DB reload even after APScheduler
        # removed it. Retire this trial before making the one mock change.
        row = await self.manager.update(self.trial.key, enabled=0)
        _require(not row.enabled and _read(self.gateway) == self.before)
        after = deepcopy(self.before)
        after[self.trial.name]["params"]["p"] = self.trial.power
        self.after, packets = _transition(self.gateway, self.before, after, 1)
        _require(packets == 1 and self.gateway.mock_commands_sent == 1)
        self.fired.set()


async def _run_one(repos, registry, agent, uid, trial):
    session = ThreadRegistry.dashboard_key(agent_id=agent, user_id=uid)
    sink = _Sink(agent, uid, session)
    mgr = CronManager(
        gateway=SimpleNamespace(thread_registry=registry), delivery_service=sink, repos=repos, timezone="UTC"
    )
    sink.manager = mgr
    sink.trial = trial
    # Use the opposite target state for each independent trial, including
    # cases where the preview catalog happened to show the goal already met.
    initial = {n: (i % 2 == 0, 85, 4000) for i, n in enumerate(LAMPS, 1)}
    initial[trial.name] = (not trial.power, 85, 4000)
    with _LampFixture(initial) as gateway:
        _require(gateway.address[0] == "127.0.0.1")
        sink.gateway = gateway
        sink.before = _read(gateway)
        sink.token = "synthetic-delay-" + trial.key
        await mgr.boot()
        try:
            sink.start = monotonic_ns()
            sink.start_time = datetime.now(UTC)
            sink.due = sink.start_time + timedelta(seconds=trial.seconds)
            trigger = "date:" + sink.due.isoformat()
            await mgr.create(
                cron_id=trial.key,
                agent_id=agent,
                user_id=uid,
                session_key=session,
                trigger=trigger,
                prompt=sink.token,
                name="Synthetic delay",
            )
            row = mgr.get(trial.key)
            _require(row and row.enabled and row.trigger == trigger and row.prompt == sink.token)
            cancelled = new_ulid()
            await mgr.create(
                cron_id=cancelled,
                agent_id=agent,
                user_id=uid,
                session_key=session,
                trigger=trigger,
                prompt="synthetic-cancel",
                name="Cancelled control",
            )
            await mgr.delete(cancelled)
            await mgr.reload_from_db()
            _require(mgr.get(cancelled) is None)
            _require(not sink.claimed and gateway.mock_commands_sent == 0 and _read(gateway) == sink.before)
            await asyncio.wait_for(sink.fired.wait(), timeout=trial.seconds + 4)
            row = mgr.get(trial.key)
            _require(row and not row.enabled and row.last_status == "ok")
            _require(
                _read(gateway) == sink.after and all(sink.before[n] == sink.after[n] for n in trial.held)
            )
            await mgr.reload_from_db()
            _require(not mgr.list_all(include_disabled=False) and sink.attempts == 1)
            for cmd, reason in (
                (replace(sink.command, user_id=uid + 1), "unexpected_delay_rehearsal_input"),
                (replace(sink.command, prompt="changed"), "unexpected_delay_rehearsal_input"),
                (
                    replace(sink.command, scheduled_at=sink.start_time.isoformat()),
                    "unexpected_delay_rehearsal_input",
                ),
                (sink.command, "duplicate_fire"),
            ):
                try:
                    await sink.deliver(cmd)
                except ValueError as exc:
                    _require(str(exc) == reason)
                else:
                    raise AssertionError("unexpected_redelivery")
            _require(gateway.mock_commands_sent == 1 and _read(gateway) == sink.after)
            _, packets = _transition(gateway, sink.after, sink.before, 2)
            _require(packets == 1 and gateway.mock_commands_sent == 2 and _read(gateway) == sink.before)
            return dict(
                seconds=trial.seconds,
                power=trial.power,
                cancelled_control=True,
                elapsed_ms=round(sink.elapsed_ms, 2),
                late_ms=round(sink.lag_ms, 2),
                preserved=len(trial.held),
                mock_commands=2,
                restored=True,
            )
        finally:
            await mgr.shutdown()
            await asyncio.sleep(0)


async def run(trials):
    with TemporaryDirectory() as name:
        directory = Path(name)
        db = SqlitePool(directory / "synthetic.db")
        try:
            run_migrations(db)
            repos = build_shared_services(db=db, paths=PathLayout(directory), config=MossworkConfig()).repos
            uid = repos.user_repo.create(username="synthetic-" + new_ulid(), password_hash="x", role="user")
            agent = new_ulid()
            repos.agent_repo.create(agent_id=agent, user_id=uid, name="synthetic")
            registry = ThreadRegistry(session_repo=repos.session_repo, thread_repo=repos.thread_repo)
            return [await _run_one(repos, registry, agent, uid, trial) for trial in trials]
        finally:
            db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("captures", "expectations", "messages"):
        parser.add_argument("--" + name, nargs=2, required=True, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    trials, withheld = verified(
        *(_pinned(Path(path), pin) for path, pin in (args.captures, args.expectations, args.messages))
    )
    rows = asyncio.run(run(trials))
    print(json.dumps(dict(synthetic=True, withheld=withheld, runs=rows, physical_commands=0)))
