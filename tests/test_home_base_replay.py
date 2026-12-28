"""The offline harness must not contain a provider or a dispatch path."""

import hashlib
from pathlib import Path

import pytest


@pytest.fixture
def app(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_replay

    return home_base_replay


def test_file_receipt_is_not_permission_or_location(app, tmp_path):
    receipt = {"candidate": {}}
    for n in app.FILES:
        (tmp_path / n).write_bytes(n.encode())
        receipt["candidate"][n] = hashlib.sha256(n.encode()).hexdigest()
    assert app.checked_adapter(tmp_path, receipt) == receipt["candidate"]
    (tmp_path / app.FILES[1]).write_bytes(b"changed")
    with pytest.raises(ValueError):
        app.checked_adapter(tmp_path, receipt)
    with pytest.raises(ValueError):
        app.checked_adapter(tmp_path, {"candidate": {}})


def test_end_to_end_local_cli(app, tmp_path, monkeypatch, capsys):
    import json
    import sys

    snapshot = {"devices": [{"label": "示例照度", "product_type": 138, "state": {"illuminance_lux": 111}}]}
    record = dict(room="合成", snapshot=snapshot, text="查示例照度的光照")
    source = tmp_path / "rows.jsonl"
    source.write_text(json.dumps(record) + "\n", "utf8")
    receipt = tmp_path / "training.json"
    receipt.write_text("{}", "utf8")
    out = tmp_path / "out.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "home_base_replay.py",
            "--input",
            str(source),
            "--output",
            str(out),
            "--receipt",
            str(receipt),
            "--adapter",
            str(tmp_path),
            "--model",
            str(tmp_path),
        ],
    )

    def score(rows):
        assert len(rows) == 2 and "111" not in str(rows)
        return [[0, 0, 1, 0, 0], [0, 1, 0, 0, 0]], 32

    monkeypatch.setattr(app, "runtime", lambda *args: score)
    app.main()
    assert json.loads(capsys.readouterr().out) == {"proposals": 1, "device_commands": 0}
    answer = json.loads(out.read_text("utf8"))
    assert answer["executed"] is False and answer["steps"] == [{"device": "示例照度", "operation": "lux"}]
    with pytest.raises(FileExistsError):
        app.main()
    for bad in ({"site_token": "a"}, {"registered_scenes": "睡前"}, {"execute": True}):
        with pytest.raises(ValueError):
            app.replay(record | bad, score)
