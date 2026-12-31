"""Synthetic room-kit CLI acceptance. The frozen scorer has no hardware path."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest
from test_home_base_room_kit import contact as contact_fixture
from test_home_base_room_kit import package, record
from test_home_base_room_kit import pair as pair_fixture
from test_home_base_room_kit import panel as panel_fixture
from test_home_base_room_kit import planner as planner_fixture
from test_home_base_room_kit import prepared as prepared_fixture

contact, panel, planner, prepared, pair = (
    contact_fixture,
    panel_fixture,
    planner_fixture,
    prepared_fixture,
    pair_fixture,
)


def test_private_batch_and_atomic_validation(prepared, pair, monkeypatch, capsys, tmp_path):
    import home_base_room_cli as cli

    kit, model, root, parent, checks = package(prepared, pair)
    pin = kit.seal(model, root, parent, checks)
    init, seen = [], []
    records = [record(), dict(record(), text="关掉甲灯")]

    def runtime(*args):
        init.append(True)

        def score(rows):
            questions = kit.room.replay.questions(records[len(seen)], final_state=True)
            assert rows == [(q["state"], q["question"]) for q in questions]
            seen.append(rows)
            return [
                [float(v == code) for v in q["codes"]]
                for q, code in zip(questions, ("stop", "stop", "hold"), strict=True)
            ], len(seen)

        return score

    monkeypatch.setattr(kit.room.kit.base.replay, "runtime", runtime)
    source, output = tmp_path / "batch.jsonl", tmp_path / "out.jsonl"
    common = ["--model", str(model), "--bundle", str(root), "--digest", pin]
    cli.main(["verify", *common])
    info = json.loads(capsys.readouterr().out)
    assert info["digest"] == pin and info["device_commands"] == 0 and not init
    data = b"".join(cli.encoded(r) + b"\n" for r in records)
    source.write_bytes(data)
    args = [*common, "--input", str(source), "--input-sha256", cli.sha(data), "--output", str(output)]
    cli.main(["replay", *args])
    stats = json.loads(capsys.readouterr().out)
    assert len(init) == 1 and len(seen) == 2
    assert stats["routes"] == {"stop": 2} and stats["device_commands"] == stats["second_batches"] == 0
    assert stats["inference_ms"] == {"median": 1.5, "p95": 2}
    assert str(tmp_path) not in str(stats) and "甲灯" not in str(stats)
    results = cli.audit._read(output, stats["output_sha256"])
    assert len(results) == stats["proposals"] == 2
    for rec, res in zip(records, results, strict=True):
        assert res["record"] == cli.sha(cli.encoded(rec))
        assert res["plan"]["executed"] is False and not ({"votes", "trace", "text"} & res.keys())
    import home_base_office_room as office

    fixture_path = tmp_path / "native.json"
    inputs = source, cli.sha(data)
    proposals = output, stats["output_sha256"]
    digest = office.export(inputs, proposals, fixture_path)
    assert office.load_fixture(fixture_path, digest) == [
        {"record": rec, "plan": res["plan"]} for rec, res in zip(records, results, strict=True)
    ]
    with pytest.raises(ValueError, match="fixture_digest_mismatch"):
        office.load_fixture(fixture_path, "f" * 64)
    with pytest.raises(FileExistsError):
        office.export(inputs, proposals, fixture_path)
    for wrong in (
        results[::-1],
        results[:1],
        [results[0], dict(results[1], plan=dict(results[1]["plan"], executed=True))],
    ):
        invalid = b"".join(cli.encoded(row) + b"\n" for row in wrong)
        bad = tmp_path / "invalid.jsonl"
        bad.write_bytes(invalid)
        with pytest.raises(ValueError):
            office.export(inputs, (bad, cli.sha(invalid)), tmp_path / "untrusted.json")
        assert not (tmp_path / "untrusted.json").exists()
    with pytest.raises(SystemExit):
        cli.main(["replay", *args])
    assert len(init) == 1 and cli.sha(output.read_bytes()) == stats["output_sha256"]
    assert str(tmp_path) not in capsys.readouterr().err

    # A corrupted final response must not publish a partial batch.
    good = kit.load(model, root, pin)
    seen.clear()

    def corrupt(rec):
        reviewed = good(rec)
        receipt = deepcopy(reviewed.receipt)
        if len(seen) == 2:
            receipt["plan"]["executed"] = True
        return replace(reviewed, receipt=receipt)

    monkeypatch.setattr(kit, "load", lambda *_: corrupt)
    with pytest.raises(ValueError):
        cli.replay(model, root, pin, source, cli.sha(data), tmp_path / "partial")
    assert len(seen) == 2 and not (tmp_path / "partial").exists()


def test_bad_final_input_rejected_before_loading(tmp_path, monkeypatch):
    import home_base_room_cli as cli

    monkeypatch.setattr(cli.kit, "load", lambda *_: pytest.fail("unexpected model load"))
    base, root = tmp_path / "base", tmp_path / "bundle"
    base.mkdir()
    root.mkdir()
    source, out = tmp_path / "private", tmp_path / "results"
    first = cli.encoded(record()) + b"\n"
    for bad in (
        b'{"a":1,"a":2}',
        b'{"x":NaN}',
        cli.encoded(dict(record(), expected="write")),
        cli.encoded(dict(record(), registered_rooms=["另一个房间"])),
        cli.encoded(dict(record(), text="")),
    ):
        source.write_bytes(first + bad)
        with pytest.raises(ValueError):
            cli.replay(base, root, "f" * 64, source, cli.sha(first + bad), out)
        assert not out.exists()
    source.write_bytes(first)
    with pytest.raises(ValueError, match="unverified_export"):
        cli.replay(base, root, "f" * 64, source, "0" * 64, out)
    for dest in (root / "new", base / "new", source, cli.Path(cli.__file__).with_suffix(".jsonl")):
        with pytest.raises(ValueError):
            cli.replay(base, root, "f" * 64, source, cli.sha(first), dest)


def test_publication_race_never_replaces_a_result(tmp_path, monkeypatch):
    import home_base_room_cli as cli

    dest = tmp_path / "first"
    link = cli.os.link

    def race(src, target):
        dest.write_bytes(b"winner")
        link(src, target)

    monkeypatch.setattr(cli.os, "link", race)
    with pytest.raises(FileExistsError):
        cli._publish(dest, b"second")
    assert list(tmp_path.iterdir()) == [dest] and dest.read_bytes() == b"winner"
