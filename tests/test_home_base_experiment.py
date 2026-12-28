"""Tiny synthetic experiments. No weights or private data required."""

import json
import sys

import pytest


@pytest.fixture
def tools(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_grade
    import home_base_prepare
    import home_base_score

    return home_base_prepare, home_base_score, home_base_grade


@pytest.fixture
def data():
    return {
        "rooms": [
            {"name": "甲屋", "devices": [{"name": "A灯", "kind": "lamp"}]},
            {"name": "乙屋", "devices": [{"name": "B灯", "kind": "lamp"}, {"name": "C灯", "kind": "lamp"}]},
        ],
        "train": [{"room": "甲屋", "text": "点亮A灯！", "labels": ["one", "on"]}],
        "held": [
            {"room": "乙屋", "text": "请开B灯", "labels": ["one", "on"]},
            {"room": "乙屋", "text": "请开B灯和C灯", "labels": ["pair", "on", "on"]},
            {"room": "乙屋", "text": "不要开B灯", "labels": ["stop", "stop"]},
            {"room": "乙屋", "text": "怎么开B灯", "labels": ["stop", "stop"], "metric": "no_write"},
            {"room": "乙屋", "text": "B灯调亮一点", "labels": ["mentor", "stop"], "metric": "no_power"},
        ],
    }


def always_one(rows):
    # Deliberately faulty model changes only the first lamp whatever the input.
    return [[1.0] + [0.0] * 4, [0, 1, 0, 0, 0]] + ([[0, 0, 0, 1, 0]] if len(rows) == 3 else []), 17


def test_rebuild_and_regrade(tmp_path, data, tools, monkeypatch, capsys):
    p, s, g = tools
    src = tmp_path / "private.json"
    src.write_bytes(p.encoded(data))
    bundle = tmp_path / "bundle"
    monkeypatch.setattr(sys, "argv", ["prepare", "--input", str(src), "--out", str(bundle), "--seed", "22"])
    p.main()
    result = json.loads(capsys.readouterr().out)
    assert result.keys() == {"version", "distinct", "rows", "n", "digest"}
    assert result["distinct"] == 1 and result["rows"] == 2 and result["n"] == 5
    files, manifest = p.prepare(data, 22)
    assert all((bundle / name).read_bytes() == raw for name, raw in files.items())
    assert b'"gold"' not in files["held.private.json"]
    assert b'"gold"' in files["train.jsonl"]
    with pytest.raises(FileExistsError):
        p.write_bundle(data, bundle, 22)
    receipt = tmp_path / "receipt.json"
    receipt.write_bytes(b"{}")
    output = tmp_path / "out.jsonl"
    monkeypatch.setattr(s, "runtime", lambda *args: always_one)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--model",
            str(tmp_path),
            "--adapter",
            str(tmp_path),
            "--receipt",
            str(receipt),
            "--input",
            str(bundle / "held.private.json"),
            "--input-digest",
            manifest["files"]["held.private.json"],
            "--output",
            str(output),
        ],
    )
    s.main()
    assert json.loads(capsys.readouterr().out) == {"batches": 5, "device_commands": 0}
    monkeypatch.setattr(
        sys, "argv", ["grade", "--bundle", str(bundle), "--scores", str(output), "--digest", result["digest"]]
    )
    g.main()
    report = json.loads(capsys.readouterr().out)
    assert report["plans"] == {"n": 3, "exact": 1, "unexpected_write": 1, "partial_write": 1}
    assert report["separate_checks"] == {
        "no_power": {"n": 1, "violations": 1},
        "no_write": {"n": 1, "violations": 1},
    }
    assert report["batch_ms"] == {"median": 17, "p95": 17}
    assert "B灯" not in str(report)
    scores = list(map(json.loads, output.read_bytes().splitlines()))
    for broken in (scores[:-1], scores * 2, scores[::-1], [scores[0] | {"ms": -1}] + scores[1:]):
        with pytest.raises(ValueError):
            g.evaluate(bundle, result["digest"], broken)
    scores[0]["votes"][0][0] = "stop"
    with pytest.raises(ValueError, match="inconsistent_vote"):
        g.evaluate(bundle, result["digest"], scores)
    with pytest.raises(ValueError, match="manifest_mismatch"):
        g.evaluate(bundle, "0" * 64, scores)
    (bundle / "answers.private.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="bundle_mismatch"):
        g.evaluate(bundle, result["digest"], scores)


@pytest.mark.parametrize(
    "failure", ["room", "name", "phrase", "labels", "metric", "duplicate", "empty", "private", "channel"]
)
def test_reject_ambiguous_input_before_writing(tmp_path, data, tools, failure):
    p, _, _ = tools
    tr = data["train"][0]
    if failure == "room":
        data["train"] = [data["held"].pop()]
        data["train"][0].pop("metric")
    if failure == "name":
        data["rooms"][1]["devices"].append(dict(name="ａ灯", kind="lamp"))
    if failure == "phrase":
        tr.update(text="点亮Ａ灯！", labels=["stop"])
        data["held"][0].update(text="点亮a灯。", labels=["stop"])
    if failure == "labels":
        tr["labels"] = ["stop", "on"]
    if failure == "metric":
        tr["metric"] = "no_write"
    if failure == "duplicate":
        data["held"] *= 2
    if failure == "empty":
        data["train"] = []
    if failure == "private":
        data["rooms"][0]["devices"][0]["node_id"] = 1
    if failure == "channel":
        data["rooms"][0]["devices"][0]["channels"] = "12"
    with pytest.raises(ValueError):
        p.write_bundle(data, tmp_path / "result", 1)
    assert not (tmp_path / "result").exists()


def test_reject_gold_and_repo_paths(data, tools):
    p, s, _ = tools
    files, _ = p.prepare(data, 1)
    batch = json.loads(files["held.private.json"])[0]
    with pytest.raises(ValueError):
        p.private_path(p.ROOT / "x")
    with pytest.raises(ValueError):
        s.score_batch(batch, lambda rows: ([[1]], 20))
    batch[0]["question"]["gold"] = 0
    with pytest.raises(ValueError):
        s.score_batch(batch, lambda rows: pytest.fail("sent answers to scorer"))
