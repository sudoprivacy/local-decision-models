import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import site_lamp_turn as site
finally:
    sys.path.pop(0)


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    root = tmp_path / "LocalDecisionModels" / "OfficeGateway"
    root.mkdir(parents=True)
    config = {"environment": "office", "ledger": str(root / "turns.sqlite")}
    return config, root / "turn.json", root


def _prepare(config):
    with closing(sqlite3.connect(config["ledger"])) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        assert db.execute("PRAGMA synchronous").fetchone() == (2,)


def _persist(config, identifier):
    records = site.PowerRecords(config)
    records.readback = (str(identifier), "set-power", "[]")
    records.closures.append((str(identifier), "user-message"))
    records.save()


def _verify(config, n):
    with closing(sqlite3.connect(config["ledger"])) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("SELECT COUNT(*) FROM field_readbacks").fetchone() == (n,)
        assert db.execute("SELECT COUNT(*) FROM absolute_closures").fetchone() == (n,)
        assert db.execute("PRAGMA synchronous").fetchone() == (2,)
        assert db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (0, 0, 0)


def test_idle_anchor_cannot_write_or_pin_a_snapshot_across_request_threads(ledger):
    config, _, _ = ledger
    _prepare(config)
    with ExitStack() as resources:
        anchor = site._retain_turn_wal(resources, *ledger)
        with pytest.raises(sqlite3.OperationalError):
            anchor.execute("CREATE TABLE forbidden(x)")
        with ThreadPoolExecutor(max_workers=3) as workers:
            list(workers.map(lambda i: _persist(config, i), range(12)))
        _verify(config, 12)
        assert not anchor.in_transaction
        assert anchor.execute("SELECT COUNT(*) FROM field_readbacks").fetchone() == (12,)
    with pytest.raises(sqlite3.ProgrammingError):
        anchor.execute("SELECT 1")
    with ExitStack() as resources:
        assert site._retain_turn_wal(resources, *ledger) is not None
        _persist(config, 1)
        _persist(config, 12)
    _verify(config, 13)


@pytest.mark.parametrize("case", ["no_local", "missing", "fixture", "other", "custom", "manual", "rollback",
                                  "malformed", "busy", "other_root"])
def test_nonstandard_or_unavailable_ledger_keeps_the_old_path(ledger, case, monkeypatch):
    config, registration, root = ledger
    path = Path(config["ledger"])
    with ExitStack() as resources:
        if case != "missing":
            _prepare(config)
        if case == "no_local":
            monkeypatch.delenv("LOCALAPPDATA")
        elif case == "fixture":
            config["environment"] = "fixture"
        elif case == "other":
            registration = root / "other.json"
        elif case == "custom":
            config["ledger"] = str(root / "archive.sqlite")
        elif case == "manual":
            root = None
        elif case == "other_root":
            root = root.parent
        elif case == "rollback":
            with closing(sqlite3.connect(path)) as db:
                assert db.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
        elif case == "malformed":
            path.write_bytes(b"not sqlite" * 1000)
        elif case == "busy":
            db = resources.enter_context(closing(sqlite3.connect(path)))
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
            db.execute("BEGIN EXCLUSIVE")
        assert site._retain_turn_wal(resources, config, registration, root) is None
        if case == "rollback":
            with closing(sqlite3.connect(path)) as db:
                assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        if case in ("missing", "custom"):
            assert not Path(config["ledger"]).exists()


def test_committed_records_survive_worker_exit_without_anchor_cleanup(ledger):
    config, _, _ = ledger
    _prepare(config)
    child = """
import os, sys
from pathlib import Path
from contextlib import ExitStack
import site_lamp_turn as site
root = Path(os.environ['LOCALAPPDATA']) / 'LocalDecisionModels' / 'OfficeGateway'
cfg = dict(ledger=str(root / 'turns.sqlite'), environment='office')
stack = ExitStack()
assert site._retain_turn_wal(stack, cfg, root / 'turn.json', root) is not None
records = site.PowerRecords(cfg)
records.readback = ('1', 'set-power', '[]')
records.closures.append(('1', 'test'))
records.save()
os._exit(0)
"""
    project = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(project / folder) for folder in ("scripts", "src")))
    subprocess.run([sys.executable, "-B", "-c", child], env=env, check=True, timeout=20,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _verify(config, 1)
