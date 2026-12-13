import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "win32", reason="Windows per-user gateway installer")
def test_turn_ledger_preserves_inflight_receipt_and_old_reader(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import office_site

    monkeypatch.setattr(office_site, "DATA", tmp_path)
    path = tmp_path / "turns.sqlite"
    with closing(sqlite3.connect(path)) as reader:
        reader.execute("CREATE TABLE in_flight (id PRIMARY KEY, pending)")
        reader.execute("INSERT INTO in_flight VALUES ('existing',1)")
        reader.commit()
        reader.execute("BEGIN")
        assert reader.execute("SELECT pending FROM in_flight").fetchone() == (1,)
        office_site.prepare_turn_ledger()
        assert reader.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        reader.rollback()
    office_site.prepare_turn_ledger()
    office_site.prepare_turn_ledger()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as former:
        assert former.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert former.execute("PRAGMA synchronous").fetchone() == (2,)
        assert former.execute("SELECT pending FROM in_flight WHERE id='existing'").fetchone() == (1,)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows per-user gateway installer")
def test_turn_ledger_keeps_remote_volume_untouched(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import office_site

    monkeypatch.setattr(office_site, "DATA", tmp_path)
    monkeypatch.setattr(office_site.ctypes.windll.kernel32, "GetDriveTypeW", lambda path: 4)
    office_site.prepare_turn_ledger()
    assert not (tmp_path / "turns.sqlite").exists()
