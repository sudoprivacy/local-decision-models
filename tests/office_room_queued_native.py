"""Opt-in MossWork queued-delivery rehearsal on disposable accounts and loopback lamps."""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep
from types import SimpleNamespace as NS

from home_base_delay_delivery import Reservation
from home_base_delay_journal import Journal
from home_base_lamp_rehearsal import _LampFixture, _read, _transition
from moss_gateway.manager import ChannelManager
from octop.config import MossworkConfig
from octop.infra.cron.delivery import CronDeliveryService, command_from_row
from octop.infra.cron.manager import CronManager
from octop.infra.db.migrate import run_migrations
from octop.infra.db.pool import SqlitePool
from octop.infra.db.repos.execution import ExecutionConflict, ExecutionRepo
from octop.infra.db.services import build_shared_services
from octop.infra.execution.gateway import GatewayExecution
from octop.infra.execution.service import ExecutionService, current_execution
from octop.infra.gateway.gateway import WS_CHANNEL_ID, Gateway
from octop.infra.gateway.threads import ThreadRegistry
from octop.infra.utils.paths import PathLayout
from octop.infra.utils.ulid import new_ulid
from office_room_delay_evidence import _pinned, _require, validate_jobs, verified

from ldm.mentor.nine_wire import LAMPS


class _TimedRepo(ExecutionRepo):
    """Observe the real commit. The experimental wake never supplies the work."""

    def __init__(self, db):
        super().__init__(db)
        self.commits = {}
        self.wake = None

    def submit(self, **kwargs):
        row = super().submit(**kwargs)
        self.commits[row["run_id"]] = (datetime.now(UTC), perf_counter_ns())
        if self.wake is not None:
            self.wake()
        return row

    def recorded(self, key, mode):
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT action FROM audit_log WHERE target=? AND action IN ('cron.run_ok','cron.run_failed')",
                (key,),
            ).fetchall()
        if not rows:
            return False
        _require(len(rows) == 1)
        _require(rows[0]["action"] == ("cron.run_failed" if mode == "lost_receipt" else "cron.run_ok"))
        return True


@contextmanager
def _db(root):
    db = SqlitePool(root / "synthetic.db")
    try:
        run_migrations(db)
        repos = build_shared_services(db=db, paths=PathLayout(root), config=MossworkConfig()).repos
        yield repos, _TimedRepo(db)
    finally:
        db.close()


def _control_id(key):
    return sha256(("cancel:" + key).encode()).hexdigest()[:32]


async def _book(root, trials):
    journal = Journal(root / "plans.db")
    journal.initialize()
    with _db(root) as (repos, _):
        registry = ThreadRegistry(session_repo=repos.session_repo, thread_repo=repos.thread_repo)
        manager = CronManager(
            gateway=NS(thread_registry=registry),
            delivery_service=None,
            repos=repos,
            timezone="UTC",
            schedules_enabled=False,
        )
        await manager.boot()
        try:
            for trial, pin, _ in trials:
                uid = repos.user_repo.create(
                    username="synthetic-" + new_ulid(), password_hash="x", role="user"
                )
                agent = new_ulid()
                repos.agent_repo.create(agent_id=agent, user_id=uid, name="synthetic")
                session = registry.dashboard_key(agent_id=agent, user_id=uid)
                thread = await registry.get_or_create_by_key(
                    session_key=session, agent_id=agent, user_id=uid, channel_type=registry.CHANNEL_DASHBOARD
                )
                plan = Reservation(
                    trial.key,
                    uid,
                    agent,
                    session,
                    thread,
                    datetime.now(UTC),
                    trial.seconds,
                    trial.name,
                    trial.power,
                    trial.held,
                    pin,
                )
                journal.stage(plan)
                row = await manager.create(**plan.spec())
                journal.arm(plan, row)
                # Another job with exactly the same fire time is cancelled before boot.
                cancelled = _control_id(plan.key)
                await manager.create(**dict(plan.spec(), cron_id=cancelled, prompt="cancel-control"))
                await manager.delete(cancelled)
        finally:
            await manager.shutdown()


def _producer(root, trials):
    asyncio.run(_book(root, trials))


def _restart(root, trials):
    # Reopen the SQLite file in a different process. No scheduler objects,
    # memory-only "claimed" set or test connection can survive this boundary.
    ctx = mp.get_context("spawn")
    process = ctx.Process(target=_producer, args=(root, trials))
    process.start()
    try:
        process.join(45)
        _require(process.exitcode == 0)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)


def _recover(root, modes):
    # Only the fault injection map comes from the driver. All execution data
    # and the commands used for replay must come from the two durable records.
    journal = Journal(root / "plans.db")
    with _db(root) as (repos, _):
        rows = repos.cron_repo.list_all(include_disabled=True)
        _require({row.cron_id for row in rows} == set(modes))
        bookings = {}
        for row in rows:
            plan = journal.recover(row)
            cmd = replace(command_from_row(row), scheduled_at=plan.due)
            _require(plan.agent not in bookings)
            bookings[plan.agent] = (plan, cmd, _control_id(plan.key), modes[plan.key])
        return bookings


class _Harness:
    """Replace only the agent, field device and dashboard recipient in this trial."""

    uses_managed_backend = True
    constraints = NS(show_thinking=False)

    def __init__(self, repos, bookings, lamps, journal):
        self.repos = repos
        self.journal = journal
        self.bookings = bookings
        self.lamps = lamps
        self.pushed, self.checked, self.writes = {}, {}, {}
        self.authorizations = 0
        self.timing = {}

    def get_row(self, agent):
        return self.repos.agent_repo.get(agent)

    async def authorize(self, user, agent):
        _require(self.get_row(agent).user_id == user == self.bookings[agent][0].user)
        self.authorizations += 1

    def default_mcp_servers(self, agent):
        return []

    def merge_turn_mcp_servers(self, *args, **kwargs):
        return []

    def default_knowledge_base_ids(self, agent):
        return []

    def cancel_stream(self, *_):
        raise AssertionError("unexpected_cancel")

    async def push_text(self, subject, text):
        thread = subject.metadata["thread_id"]
        _require(thread not in self.pushed)
        self.pushed[thread] = text

    async def stream(self, agent, request):
        entered = perf_counter_ns()
        active = current_execution.get()
        _require(active is not None and agent not in self.checked)
        plan, _, _, mode = self.bookings[agent]
        gateway, before = self.lamps[agent]
        service = active.service
        repo = service.repo
        commit, tick = repo.commits[active.run["run_id"]]
        self.timing[agent] = dict(
            enqueue_ms=round((commit - datetime.fromisoformat(plan.due)).total_seconds() * 1000, 2),
            queue_to_agent_ms=round((entered - tick) / 1e6, 2),
        )
        _require(min(self.timing[agent].values()) >= 0)
        await active.check()
        scheduled = await service.io.run(repo.scheduled, plan.key, plan.due)
        if mode == "cancel_queued":
            # Simulate cancellation after enqueue while the worker is in flight.
            _require(await asyncio.to_thread(self.journal.cancel, plan))
            await self.manager.delete(plan.key)
        now = datetime.now(UTC)
        try:
            plan.verify(
                run=active.run,
                scheduled=scheduled,
                current=self.manager.get(plan.key),
                request=request,
                now=now,
                grace=timedelta(seconds=60),
            )
        except ValueError:
            if mode != "cancel_queued" or self.manager.get(plan.key) is not None:
                raise
            self.checked[agent] = "cancelled"
            yield {"type": "token", "content": "cancelled"}
            return
        self.checked[agent] = round((now - datetime.fromisoformat(plan.due)).total_seconds() * 1000, 2)
        _require(_read(gateway) == before)
        if mode == "cancel_saved":
            # The owner cancelled after initial validation and its process
            # stopped before removing the cron row. The row is still enabled.
            _require(await asyncio.to_thread(self.journal.cancel, plan))
            _require(self.manager.get(plan.key).enabled == 1)
        claimed = await asyncio.to_thread(
            self.journal.claim,
            plan,
            run=active.run,
            request=request,
            grace=timedelta(seconds=60),
            scheduled=lambda: repo.scheduled(plan.key, plan.due),
            current=lambda: self.manager.get(plan.key),
        )
        if not claimed:
            _require(mode == "cancel_saved")
            await self.manager.update(plan.key, enabled=0)
            self.checked[agent] = "cancelled"
            yield {"type": "token", "content": "cancelled"}
            return
        _require(mode in ("apply", "lost_receipt", "cancel_late"))
        if mode == "cancel_late":
            _require(not await asyncio.to_thread(self.journal.cancel, plan))
        await service.io.run(repo.start_harness_tool, *active.fence, plan.key, "loopback.power", plan.binding)
        current = self.manager.get(plan.key)
        plan.verify(
            run=active.run,
            scheduled=await service.io.run(repo.scheduled, plan.key, plan.due),
            current=current,
            request=request,
            now=datetime.now(UTC),
            grace=timedelta(seconds=60),
        )
        # Retire before submitting the single simulated write. A failure after
        # this point must never be interpreted as permission to send again.
        row = await self.manager.update(plan.key, enabled=0)
        _require(row == replace(current, enabled=0, updated_at=row.updated_at))
        await active.check()
        _require(row == self.manager.get(plan.key))
        _require(_read(gateway) == before)
        after = deepcopy(before)
        after[plan.target]["params"]["p"] = plan.power
        observed, packets = _transition(gateway, before, after, 1)
        self.timing[agent]["agent_to_readback_ms"] = round((perf_counter_ns() - entered) / 1e6, 2)
        _require(packets == 1 and observed == after)
        self.writes[agent] = observed
        if mode == "lost_receipt":
            raise OSError("synthetic_interruption_after_change")
        await asyncio.to_thread(self.journal.confirm, plan, active.run)
        await service.io.run(repo.finish_harness_tool, *active.fence, plan.key)
        yield {"type": "token", "content": "verified"}


def _runtime(repos, repo, bookings, lamps, root):
    harness = _Harness(repos, bookings, lamps, Journal(root / "plans.db"))
    gateway = Gateway(agent_manager=harness, repos=repos)
    gateway._channel_manager = ChannelManager({WS_CHANNEL_ID: harness})
    gateway._processor = NS()  # unused by the cron agent branch
    delivery = CronDeliveryService(gateway=gateway, agent_manager=harness, repos=repos)
    harness.manager = CronManager(gateway=gateway, delivery_service=delivery, repos=repos, timezone="UTC")
    runtime = NS(gateway=gateway, agent_registry=harness, cron_manager=harness.manager)
    server = NS(app_runtime=runtime, employee_resources=harness, services=repos)
    worker = ExecutionService(repo, node="synthetic-" + new_ulid(), incarnation=new_ulid(), role="monolith")
    harness.execution = GatewayExecution(server, worker)
    return worker, harness, delivery


async def _wait(manager, repo, bookings):
    pending = set(bookings)
    while pending:
        for agent in list(pending):
            plan, _, _, mode = bookings[agent]
            run = repo.scheduled(plan.key, plan.due)
            if not run or run["state"] in {"queued", "running"}:
                continue
            _require(run["state"] == ("unknown" if mode == "lost_receipt" else "completed"))
            if not repo.recorded(plan.key, mode):
                continue
            if mode != "cancel_queued":
                row = manager.get(plan.key)
                if row.last_status is None:
                    continue
                _require(not row.enabled and row.last_status == ("error" if mode == "lost_receipt" else "ok"))
            pending.remove(agent)
        if pending:
            await asyncio.sleep(0.05)


async def _repeat(delivery, repo, bookings):
    for plan, cmd, cancelled, mode in bookings.values():
        first = repo.scheduled(plan.key, plan.due)
        _require(first is not None and repo.scheduled(cancelled, plan.due) is None)
        try:
            await delivery.deliver(cmd)
        except ExecutionConflict as exc:
            _require(mode == "lost_receipt" and str(exc) == "cron_execution_incomplete")
        else:
            _require(mode != "lost_receipt")
        _require(repo.scheduled(plan.key, plan.due) == first)


async def _exercise(root, bookings, lamps, wake, *, downtime=False):
    with _db(root) as (repos, repo):
        worker, harness, delivery = _runtime(repos, repo, bookings, lamps, root)
        if wake:
            loop = asyncio.get_running_loop()
            repo.wake = lambda: loop.call_soon_threadsafe(worker.notifications.changed.set)
        manager = harness.manager
        _require(all(manager.get(c) is None for _, _, c, _ in bookings.values()))
        now = datetime.now(UTC)
        ages = {p.key: (now - datetime.fromisoformat(p.due)).total_seconds() for p, *_ in bookings.values()}
        expired = {key: "expired" for key, age in ages.items() if age > 60}
        if downtime:
            _require(expired and len(expired) < len(bookings) and min(ages.values()) > 0)
        else:
            _require(max(ages.values()) < 0)
        live = {agent: b for agent, b in bookings.items() if b[0].key not in expired}
        try:
            await manager.boot(paused=True)
            _require(await harness.journal.reconcile(manager, ages) == expired)
            _require(not await harness.journal.reconcile(manager, ages))
            await worker.start()
            manager.resume()
            await asyncio.wait_for(_wait(manager, repo, live), max(p.seconds for p, *_ in live.values()) + 12)
            await manager.reload_from_db()
            _require(not manager.list_all(include_disabled=False))
            _require(set(harness.checked) == set(live))
            _require(harness.authorizations == 2 * len(live))
            await asyncio.wait_for(_repeat(delivery, repo, live), timeout=8)
        finally:
            await manager.shutdown()
            await worker.close()
    # Use fresh runtime objects, a new pool and the durable run, not an
    # in-memory token cache, to check replay of a completed or unknown run.
    with _db(root) as (repos, repo):
        worker, again, delivery = _runtime(repos, repo, bookings, lamps, root)
        try:
            await asyncio.wait_for(_repeat(delivery, repo, live), timeout=8)
            _require(not again.checked and not again.pushed)
            for plan, _, control, _ in bookings.values():
                if plan.key in expired:
                    _require(not again.manager.get(plan.key).enabled)
                    _require(repo.scheduled(plan.key, plan.due) is None)
                    _require(repo.scheduled(control, plan.due) is None)
        finally:
            await worker.close()
    results = []
    for agent, (plan, _, _, mode) in bookings.items():
        gateway, before = lamps[agent]
        if plan.key in expired:
            _require(again.journal.inspect(plan.key) == (plan, "expired"))
            _require(plan.thread not in harness.pushed and agent not in harness.writes)
            _require(gateway.mock_commands_sent == 0 and _read(gateway) == before)
            results.append(
                dict(
                    mode="expired",
                    journal="expired",
                    seconds=plan.seconds,
                    late_ms=round(ages[plan.key] * 1000, 2),
                    loopback_commands=0,
                )
            )
            continue
        cancelled = mode in ("cancel_queued", "cancel_saved")
        expected = "cancelled" if cancelled else None if mode == "lost_receipt" else "verified"
        phase = "attempted" if mode == "lost_receipt" else expected
        _require(again.journal.inspect(plan.key) == (plan, phase))
        _require(harness.pushed.get(plan.thread) == expected)
        if cancelled:
            _require(harness.checked[agent] == "cancelled" and agent not in harness.writes)
            _require(gateway.mock_commands_sent == 0 and _read(gateway) == before)
        else:
            current = _read(gateway)
            _require(gateway.mock_commands_sent == 1 and current == harness.writes[agent])
            _require(current[plan.target]["params"]["p"] is plan.power)
            _require(all(before[n] == current[n] for n in before if n != plan.target))
            _, count = _transition(gateway, current, before, 2)
            _require(count == 1 and gateway.mock_commands_sent == 2 and _read(gateway) == before)
        results.append(
            dict(
                mode=mode,
                journal=phase,
                power=plan.power,
                seconds=plan.seconds,
                late_ms=harness.checked[agent],
                loopback_commands=gateway.mock_commands_sent,
                **harness.timing[agent],
            )
        )
    return results


def run(trials, *, wake=False, downtime=False):
    validate_jobs(trials)
    if downtime:
        delays = {plan.seconds for plan, _, mode in trials if mode == "apply"}
        _require(
            all(mode == "apply" for _, _, mode in trials)
            and len(delays) > 1
            and min(delays - {min(delays)}) - min(delays) >= 10
        )
    with TemporaryDirectory() as td, ExitStack() as stack:
        root = Path(td)
        lamps = {}
        modes = {plan.key: mode for plan, _, mode in trials}
        _restart(root, trials)
        if downtime:
            # No scheduler is running. Use the stored start times, not a
            # modified clock, to straddle the scheduler's 60-second limit.
            journal = Journal(root / "plans.db")
            first = min(datetime.fromisoformat(journal.inspect(k)[0].due) for k in modes)
            wait = (first + timedelta(seconds=65) - datetime.now(UTC)).total_seconds()
            _require(0 < wait <= 95)
            sleep(wait)
        bookings = _recover(root, modes)
        # Check from the driver's independent expected values only after
        # reconstruction. Never supply fallback job data to the worker.
        _require(
            {(p.key, p.target, p.power, p.seconds, p.preserve, p.source) for p, *_ in bookings.values()}
            == {(t.key, t.name, t.power, t.seconds, t.held, pin) for t, pin, _ in trials}
        )
        for agent, (plan, *_rest) in bookings.items():
            initial = {name: (i % 2 == 0, 85, 4000) for i, name in enumerate(LAMPS, 1)}
            initial[plan.target] = (not plan.power, 85, 4000)
            gateway = stack.enter_context(_LampFixture(initial))
            _require(gateway.address[0] == "127.0.0.1")
            lamps[agent] = (gateway, _read(gateway))
        return asyncio.run(_exercise(root, bookings, lamps, wake, downtime=downtime))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("captures", "expectations", "messages"):
        parser.add_argument("--" + name, nargs=2, required=True, metavar=("PATH", "SHA256"))
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--faults", action="store_true")
    variants.add_argument(
        "--downtime", action="store_true", help="Restart 65 seconds after the first due time"
    )
    variants.add_argument("--burst", action="store_true", help="Use six isolated copies of the first plan")
    parser.add_argument("--wake", action="store_true")
    args = parser.parse_args()
    files = [args.captures, args.expectations, args.messages]
    trials, withheld = verified(*(_pinned(Path(path), pin) for path, pin in files))
    pin = sha256("".join(h for _, h in files).encode()).hexdigest()
    if args.faults:
        plan = trials[0]
        jobs = [
            (replace(plan, key=key), pin, mode)
            for key, mode in [
                ("1" * 32, "cancel_queued"),
                ("2" * 32, "lost_receipt"),
                ("3" * 32, "cancel_saved"),
                ("4" * 32, "cancel_late"),
            ]
        ]
    elif args.burst:
        jobs = [
            (replace(trials[0], key=sha256(f"copy-{i}".encode()).hexdigest()[:32]), pin, "apply")
            for i in range(6)
        ]
    else:
        jobs = [(trial, pin, "apply") for trial in trials]
    results = run(jobs, wake=args.wake, downtime=args.downtime)
    print(
        json.dumps(
            dict(
                synthetic=True,
                wake=args.wake,
                burst=args.burst,
                downtime=args.downtime,
                withheld=withheld,
                runs=results,
                physical_commands=0,
            )
        )
    )
