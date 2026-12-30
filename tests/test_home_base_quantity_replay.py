"""Private replay boundary, with a synthetic package and no device access."""

import json
from pathlib import Path

import pytest
from test_home_base_request_kit import contact, panel, planner, prepared, record  # noqa: F401


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_quantity_replay

    return home_base_quantity_replay


def test_complete_batch_reuses_model_and_preserves_sources(tool, prepared, monkeypatch, tmp_path):  # noqa: F811
    kit, model, root, pin, rev, members = prepared
    q = tool.preview
    parent = kit.seal(model, root, pin, rev, members, check_count=True)
    expected = q.digest(parent)
    starts = []
    records = [record(), record() | dict(text="甲灯调到五成")]

    def runtime(*args):
        starts.append(True)

        def score(xs):
            assert len(xs) == 3
            return [
                [float(o == v) for o in row["options"]]
                for (_, row), v in zip(
                    xs, [q.h._ROUTES["stop"], "暂不处理", q.turn._OPTIONS["hold"]], strict=True
                )
            ], 1

        return score

    monkeypatch.setattr(kit.edits.core.contact.base.replay, "runtime", runtime)
    src = tmp_path / "in"
    out = tmp_path / "out"
    src.write_bytes(b"".join(q.encoded(r) + b"\n" for r in records))
    args = model, root, parent, expected, src, out, q.sha(src.read_bytes())
    stats = tool.replay(*args)
    assert starts == [True] and stats["typed"] == 1 and stats["proposals"] == 2
    assert stats["device_commands"] == 0 and stats["output_digest"] == q.sha(out.read_bytes())
    assert "甲灯" not in str(stats)
    for row, r in zip(out.read_bytes().splitlines(), records, strict=True):
        item = json.loads(row)
        assert item["record"] == q.sha(q.encoded(r)) and item["plan"]["executed"] is False
    with pytest.raises(ValueError, match="new_private_result"):
        tool.replay(*args)
    assert starts == [True]


@pytest.mark.parametrize("bad", ["mismatch", "duplicate", "empty", "invalid_row", "root", "oversize"])
def test_fail_before_loading_model(tool, tmp_path, bad, monkeypatch):
    def fail(*a):
        pytest.fail("loaded model")

    monkeypatch.setattr(tool.preview, "load", fail)
    src = tmp_path / "in"
    root = tmp_path / "kit"
    out = root / "out" if bad == "root" else tmp_path / "out"
    blob = {
        "duplicate": b'{"text":"a","text":"b"}',
        "empty": b"",
        "invalid_row": b"{}",
        "oversize": b"x" * 262145,
    }.get(bad, tool.encoded(record()))
    src.write_bytes(blob)
    with pytest.raises(ValueError):
        tool.replay(
            tmp_path / "model",
            root,
            "0" * 64,
            "1" * 64,
            src,
            out,
            "wrong" if bad == "mismatch" else tool.sha(blob),
        )
    assert not out.exists()


@pytest.mark.parametrize("bad", ["binding", "execute", "mode"])
def test_no_partial_output_on_wrong_receipt(tool, tmp_path, bad, monkeypatch):
    src = tmp_path / "in"
    out = tmp_path / "out"
    src.write_bytes((tool.encoded(record()) + b"\n") * 2)
    calls = []

    def propose(r):
        calls.append(r)
        error = bad if len(calls) == 2 else ""
        return dict(
            record="wrong" if error == "binding" else tool.sha(tool.encoded(r)),
            plan=dict(executed=error == "execute", mode="live" if error == "mode" else "advice"),
            trial=tool.preview.VERSION,
        )

    monkeypatch.setattr(tool.preview, "load", lambda *a: propose)
    with pytest.raises(ValueError, match="invalid_local_advice"):
        tool.replay(
            tmp_path / "model", tmp_path / "kit", "0" * 64, "1" * 64, src, out, tool.sha(src.read_bytes())
        )
    assert not out.exists() and len(calls) == 2
