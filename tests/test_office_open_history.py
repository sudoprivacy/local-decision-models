"""Synthetic SQLite history only. No dashboard server, network or device."""

import asyncio
import sqlite3
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from types import SimpleNamespace as Obj

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "office-windows"))
import office_history_ready as history  # noqa: E402
import office_open_history as opened  # noqa: E402
import office_open_rollout as rollout  # noqa: E402

ROOT = {"configurable": {"thread_id": "demo", "checkpoint_ns": ""}}
SCOPE = (1, "agent", "demo", "session", "model")


@pytest.fixture
def fixture_db(tmp_path):
    sc = pytest.importorskip("moss_memory.storage.backends.sqlite_checkpoint")
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.base import empty_checkpoint
    from langgraph.checkpoint.serde.jsonplus import _DeltaSnapshot

    mod = types.ModuleType("test_saver")
    source = history.build_checkpoint_overlay(Path(sc.__file__).read_bytes())
    exec(compile(source, "test_saver.py", "exec"), mod.__dict__)
    db = tmp_path / "fixture.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        saver = mod.CompactSqliteSaver(conn)

        def append(config, label):
            checkpoint = empty_checkpoint()
            if label:
                msg = HumanMessage(content=label * history.MIN_BYTES, id="human")
                checkpoint["channel_values"] = {
                    "memory_contents": ["memory" * 210],
                    "messages": _DeltaSnapshot([msg]),
                }
            return saver.put(config, checkpoint, {}, {})

        seed = append(ROOT, "a")
        checkpoint = append(seed, None)
        yield Obj(path=db, saver=saver, head=checkpoint, append=append, db=conn)


def start(f):
    h = history.ReceiptPairHistory("demo")
    f.saver.codec.office_history = h
    return h


def prime(h, f):
    return opened.prime(h, f.saver, f.path, 0, time.monotonic() + 2, ROOT)


def current(f):
    item = f.saver.get_delta_channel_history(config=ROOT, channels=["messages"])["messages"]
    return item["seed"].value[0]


def test_open_reconstructs_fresh_instances_then_falls_back(fixture_db):
    f = fixture_db
    h = start(f)
    count = f.db.total_changes
    assert prime(h, f)
    first = current(f)
    first.content = "modified"
    assert current(f).content == "a" * history.MIN_BYTES
    assert current(f).content == "a" * history.MIN_BYTES
    assert h.hits == 2 and f.db.total_changes == count


def test_changed_snapshot_is_not_used(fixture_db):
    f = fixture_db
    h = start(f)
    assert prime(h, f)
    f.append(f.append(f.head, "b"), None)
    assert current(f).content == "b" * history.MIN_BYTES
    assert h.hits == 0


def test_new_delta_is_present_with_same_seed(fixture_db):
    f = fixture_db
    h = start(f)
    assert prime(h, f)
    f.saver.put_writes(f.head, [("messages", "added after open")], "task")
    top = f.append(f.head, None)
    item = f.saver.get_delta_channel_history(config=top, channels=["messages"])["messages"]
    assert item["writes"][-1][-1] == "added after open"
    assert h.hits == 1


def test_foreground_still_checks_external_blobs(fixture_db):
    f = fixture_db
    h = start(f)
    assert prime(h, f)
    f.db.execute("DELETE FROM hm_checkpoint_blobs")
    f.db.commit()
    with pytest.raises(ValueError, match="Missing checkpoint content"):
        current(f)
    assert h.hits == 0


@pytest.mark.parametrize("interrupt", ["detach", "read"])
def test_foreground_never_joins_optional_reader(fixture_db, monkeypatch, interrupt):
    f = fixture_db
    h = start(f)
    real = opened._snapshot
    pending, release = Event(), Event()

    def gate(*args):
        raw = real(*args)
        pending.set()
        assert release.wait(5)
        return raw

    monkeypatch.setattr(opened, "_snapshot", gate)
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(prime, h, f)
        try:
            assert pending.wait(5)
            if interrupt == "detach":
                h.clear()
            else:
                assert current(f).content.startswith("a")
            assert not job.done()
        finally:
            release.set()
        assert not job.result(timeout=5)
    assert h.hits == 0



def test_reject_unknown_source():
    with pytest.raises(ValueError, match="unverified"):
        opened.build_page_overlay(b"unknown")


def test_scope_coalescing_and_detach(tmp_path, monkeypatch):
    binding = tmp_path / "binding"
    marker = tmp_path / "marker"
    binding.write_bytes(b"registration")
    marker.write_bytes(history.receipt_marker(SCOPE, binding.read_bytes()))
    saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
    harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
    row = Obj(user_id=1, agent_id="agent", thread_id="demo", session_key="session",
              channel_type="dashboard", model_ref="model")
    auth = Obj(**vars(row))
    gateway = Obj(require_session=lambda *_: auth)
    manager = Obj(get_agent=lambda _: harness, get_row=lambda _: Obj(default_model="model"))
    server = Obj(app_runtime=Obj(agent_registry=manager, gateway=gateway))
    calls = []

    async def run():
        owner = history.RegisteredHistory(SCOPE, marker, binding, binding.read_bytes())
        hook = opened.OpenOnView(owner, tmp_path / "db")
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "run_in_executor", lambda *args: calls.append(args))
        args = dict(server=server, user=Obj(id=1), row=row, offset=0, cursor=None, as_user=None)
        page = dict(thread_id="demo", history_status="ready", turn_active=False, history_loading=False)
        for bad in (dict(offset=1), dict(cursor="cursor"), dict(as_user=1), dict(user=Obj(id=True))):
            hook.after_page(**{**args, **bad}, page=page)
        for bad in (dict(turn_active=True), dict(history_loading=True), dict(hitl_pending=True),
                    dict(thread_id="other"), dict(history_status="failed")):
            hook.after_page(**args, page={**page, **bad})
        for key in vars(row):
            hook.after_page(**{**args, "row": Obj(**{**vars(row), key: "other"})}, page=page)
        auth.session_key = "stale"
        hook.after_page(**args, page=page)
        assert not calls and not hasattr(saver.codec, "office_history")
        auth.session_key = "session"
        row.model_ref = None
        hook.after_page(**args, page=page)
        hook.after_page(**args, page=page)
        assert len(calls) == 1
        assert type(saver.codec.office_history) is history.ReceiptPairHistory
        binding.write_bytes(b"new registration")
        hook.after_page(**args, page=page)
        assert saver.codec.office_history is None
        assert not calls[0][1](*calls[0][2:])
        assert len(calls) == 1

    asyncio.run(run())


@pytest.fixture
def route():
    """Load the pinned route with a synthetic dashboard on the real runtime."""
    import os

    if "LDM_OFFICE_HISTORY_ROUTE" not in os.environ:
        pytest.skip("requires the pinned office history route")
    mod = types.ModuleType("test_office_history_router")
    mod.__package__ = "octop.api.routers.chat"
    path = Path(os.environ["LDM_OFFICE_HISTORY_ROUTE"])
    exec(opened.build_page_overlay(path.read_bytes()), mod.__dict__)
    return mod


def test_hook_runs_after_original_checks_and_preserves_page(route, fixture_db, monkeypatch, tmp_path):
    calls = []
    row = Obj(agent_id="agent", user_id=1, channel_type="dashboard", thread_id="demo",
              session_key="session", model_ref="model", artifacts=None,
              conversation_mode="craft", pending_plan_path=None)
    gateway = Obj(ws_hub=Obj(is_turn_active=lambda _: False),
                  thread_registry=Obj(get_thread=lambda _: row),
                  processor=Obj(hitl_coordinator=Obj(store=None)))
    messages = Obj(projection_status=lambda _: "ready")
    app = Obj(gateway=gateway)
    server = Obj(services=Obj(thread_message_repo=messages), app_runtime=app)
    row.execution_mode_locked = False
    monkeypatch.setattr(route, "require_agent_row", lambda *a, **kw: None)
    monkeypatch.setattr(route, "_load_projected_thread_messages", lambda *a, **kw: ([], False))
    monkeypatch.setattr(route, "pending_hitl_payload", lambda *a, **kw: None)
    monkeypatch.setattr(route, "_agent_facing_workspace_dir", lambda *a, **kw: None)
    monkeypatch.setattr(route, "thread_artifacts_payload", lambda *a, **kw: {})
    monkeypatch.setattr(route, "_hitl_policy_payload", lambda *a, **kw: {})

    def observe(*args, **kw):
        calls.append(kw)
        raise RuntimeError("optional reader unavailable")

    async def run():
        async def get(uid):
            return await route.get_thread_history("agent", "demo", server=server, user=Obj(id=uid))

        first = await get(1)
        monkeypatch.setattr(route, "_office_open_history", Obj(after_page=observe), raising=False)
        with pytest.raises(route.MossworkError):
            await get(2)
        assert calls == []
        assert await get(1) == first
        assert calls == [dict(offset=0, cursor=None, as_user=None)]

        binding = tmp_path / "binding"
        marker = tmp_path / "marker"
        binding.write_bytes(b"registration")
        marker.write_bytes(history.receipt_marker(SCOPE, binding.read_bytes()))
        owner = history.RegisteredHistory(SCOPE, marker, binding, binding.read_bytes())
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=fixture_db.saver))
        gateway.require_session = lambda *_: row
        app.agent_registry = Obj(get_agent=lambda _: harness)
        reports = []
        allow = False
        harness._checkpointer_instance._backend = Obj(_db_path=str(fixture_db.path))
        route._office_open_history = opened.OpenOnView(
            owner, enabled=lambda: allow, report=lambda phase, **kw: reports.append(phase)
        )
        assert await get(1) == first
        assert owner._history is None
        allow = True
        done = asyncio.get_running_loop().create_future()
        original = opened.prime
        loop = asyncio.get_running_loop()

        def worker(*args):
            ok = original(*args)
            loop.call_soon_threadsafe(done.set_result, ok)
            return ok

        monkeypatch.setattr(opened, "prime", worker)
        try:
            assert await get(1) == first
            assert await asyncio.wait_for(done, 3)
            assert current(fixture_db).content.startswith("a")
            assert owner._history.hits == 1
            for _ in range(25):
                if "consumed" in reports:
                    break
                await asyncio.sleep(0.05)
            assert reports == ["ready", "consumed"]
        finally:
            owner.close()
        assert fixture_db.saver.codec.office_history is None

    asyncio.run(run())


@pytest.mark.parametrize("case", ["expired", "wrong_thread", "unregistered", "missing", "unsupported"])
def test_optional_work_cannot_create_or_rebind(fixture_db, case):
    f = fixture_db
    h = start(f)
    deadline = time.monotonic() + 2
    config = ROOT
    path = f.path
    if case == "expired":
        deadline = time.monotonic() - 1
    elif case == "wrong_thread":
        config = {"configurable": {"thread_id": "other"}}
    elif case == "unregistered":
        f.saver.codec.office_history = None
    elif case == "missing":
        path = f.path.with_name("missing.sqlite")
    elif case == "unsupported":
        f.saver._office_history_sha = "unknown"
    assert not opened.prime(h, f.saver, path, 0, deadline, config)
    assert h.hits == 0 and h._slot is None
    assert current(f).content.startswith("a")
    # The ordinary read can seed the next ACK wait but cannot consume a copy.
    assert h.hits == 0
    assert h._slot is None or h._slot[3] is None
    if case == "missing":
        assert not path.exists()


def test_release_rejects_unpinned_entry_and_malformed_digests(monkeypatch):
    source = b'if True:\n                record("office-receipt-history-v1", active=bool(_pair_active))\n'
    with pytest.raises(ValueError, match="unverified"):
        rollout.build_launcher(source, "a" * 64, "b" * 64)
    monkeypatch.setattr(rollout, "LAUNCHER_SHA", rollout._hash(source))
    with pytest.raises(ValueError, match="digest"):
        rollout.build_launcher(source, "a" * 64, "." * 64)
    staged = rollout.build_launcher(source, "a" * 64, "b" * 64)
    assert b"office-open-history-v1" in staged and staged.startswith(source.rstrip())
    with pytest.raises(ValueError, match="unverified"):
        rollout.build_launcher(staged, "a" * 64, "b" * 64)


def test_missing_open_switch_does_not_import_or_replace_owner(tmp_path, monkeypatch):
    scope = SCOPE
    owner = Obj(_enabled=lambda: True, _scope=scope, _marker=b"receipt")
    monkeypatch.setitem(sys.modules, "octop.infra.agents.dashboard_receipt", Obj(_office_receipt_pilot=owner))
    pair = {"_dashboard": lambda _: (scope, None, b"binding")}
    assert not rollout.activate(tmp_path, tmp_path, pair, {}, None)
    (tmp_path / "open.txt").write_bytes(b"office-open-v1 " + b"a" * 64)
    assert not rollout.activate(tmp_path, tmp_path, pair, {}, None)
    assert owner._scope == scope


def test_reject_loading_after_router_import(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setitem(sys.modules, rollout.CHAT, Obj())
    with pytest.raises(RuntimeError, match="fresh office bootstrap"):
        rollout.load_dashboard(tmp_path, tmp_path, {}, None)
