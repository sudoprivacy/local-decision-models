"""The selector is the only added process. Both workers are opaque and pinned."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

TURN = dict(
    schema="residential.review_power.v1",
    request_id="a" * 32,
    text="打开灯带1，灯带2不动",
    synthetic_preview=True,
)
REJECT = b'{"error":"unavailable"}\n'
ORIGINAL = """
import sys
from pathlib import Path
assert len(sys.argv)==1
raw=sys.stdin.buffer.read()
Path(sys.argv[0]).with_suffix(".seen").write_bytes(raw)
sys.stdout.buffer.write(b'{ "original": true }\\n')
"""
PREVIEW = """
import hashlib,json,sys
from pathlib import Path
packet=json.load(sys.stdin.buffer)
Path(sys.argv[0]).with_suffix(".seen").write_text(json.dumps(sys.argv[1:]))
digest=hashlib.sha256(json.dumps(packet,sort_keys=True,separators=(",",":")).encode()).hexdigest()
reply=dict(schema=packet["schema"],request_id=packet["request_id"],binding=digest,synthetic_preview=True,
    message="preview",cloud=False,executed=False,scheduled=False)
sys.stdout.buffer.write(json.dumps(reply).encode()+b"\\n")
"""


def frame(**updates):
    return json.dumps({**TURN, **updates}, ensure_ascii=False).encode() + b"\n"


def worker(tmp_path, prefix, source):
    f = tmp_path / "child.pyz"
    with ZipFile(f, "w") as z:
        z.writestr("__main__.py", source)
    f.chmod(0o600)
    pin = hashlib.sha256(f.read_bytes()).hexdigest()
    return pin, f.rename(tmp_path / f"review-{prefix}-{pin}.pyz")


@pytest.fixture
def selector(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_preview_selector

    return home_base_preview_selector


@pytest.fixture
def pair(tmp_path, selector):
    tmp_path.chmod(0o700)
    old, first = worker(tmp_path, "power", ORIGINAL)
    new, second = worker(tmp_path, "preview", PREVIEW)
    dest = tmp_path / "select.pyz"
    pin = selector.build(dest, old, new)
    assert selector.build(tmp_path / "again.pyz", old, new) == pin
    assert hashlib.sha256(dest.read_bytes()).hexdigest() == pin
    with pytest.raises(FileExistsError):
        selector.build(dest, old, new)
    return dest, first, second


def run(zip_path, raw, *args):
    return subprocess.run(
        [sys.executable, "-I", "-u", "-B", str(zip_path), *map(str, args)],
        input=raw,
        capture_output=True,
        timeout=15,
        check=True,
    ).stdout


def test_preview_and_native_are_disjoint(pair):
    app, orig, trial = pair
    d = app.parent / "private"
    result = json.loads(run(app, frame(), "--directory", d))
    assert result["message"] == "preview" and result["synthetic_preview"] is True
    assert json.loads(trial.with_suffix(".seen").read_bytes()) == ["--directory", str(d)]
    assert not orig.with_suffix(".seen").exists()
    assert json.loads(run(app, frame())) == result
    assert json.loads(trial.with_suffix(".seen").read_bytes()) == []
    trial.unlink()
    raw = b'{ "mixed_plan" : true, "arbitrary" : [2,3] }\n'
    assert run(app, raw, "--directory", d) == b'{ "original": true }\n'
    assert orig.with_suffix(".seen").read_bytes() == raw


def test_missing_or_changed_trial_never_reaches_original(pair):
    app, orig, trial = pair
    assert run(app, frame(), "--directory", "relative") == REJECT
    trial.write_bytes(orig.read_bytes())
    assert run(app, frame()) == REJECT
    trial.unlink()
    assert run(app, frame()) == REJECT
    assert not orig.with_suffix(".seen").exists()


def test_missing_original_does_not_affect_preview(pair):
    app, orig, trial = pair
    orig.unlink()
    assert run(app, b'{"lamps":[]}\n') == REJECT
    assert not trial.with_suffix(".seen").exists()
    assert json.loads(run(app, frame()))["message"] == "preview"


@pytest.mark.parametrize(
    "raw",
    [
        frame(synthetic_preview=1),
        frame(synthetic_preview=False),
        frame(lamps={}),
        frame(observed_at=1),
        frame(mixed_plan=True),
        frame(review_only=True),
        frame(pair_only=True),
        frame(text=" a\nb"),
        frame(text="<|bad"),
        frame(text=" "),
        frame(text="a" * 301),
        frame(request_id="b" * 33),
        frame(schema="wrong"),
        frame(directory="/tmp"),
        frame() + frame(),
        frame()[:-1],
        b'{"synthetic_preview":true,"synthetic_preview":false}\n',
        b'{"a":{"x":1,"x":2}}\n',
        b"[1]\n",
        b" " * 16384 + b"{}\n",
        b"\xff\n",
    ],
)
def test_invalid_request_never_enters_a_worker(tmp_path, raw, monkeypatch, selector):
    monkeypatch.setattr(selector, "_worker", lambda *a: pytest.fail("unexpected worker"))
    with pytest.raises(ValueError):
        selector.route(raw, tmp_path, "0" * 64, "1" * 64)


@pytest.mark.parametrize(
    "bad",
    [
        dict(executed=True),
        dict(scheduled=0),
        dict(cloud=None),
        dict(schema="other"),
        dict(binding="a" * 64),
        dict(request_id="b" * 32),
        dict(synthetic_preview=False),
        dict(message=" "),
        dict(extra=True),
    ],
)
def test_preview_must_be_bound_and_inert(bad, selector):
    from ldm.mentor.office_preview import synthetic_response

    reply = synthetic_response(TURN, room_preview=lambda _: "ok")
    selector._check_answer(TURN, reply)
    with pytest.raises(ValueError):
        selector._check_answer(TURN, {**reply, **bad})


def test_validate_after_call(pair, monkeypatch, selector):
    app, orig, trial = pair

    def replaced(*args, **kwargs):
        assert kwargs["timeout"] < 15
        orig.write_bytes(b"changed")
        return subprocess.CompletedProcess(args, 0, b'{"ok":true}\n')

    monkeypatch.setattr(selector.subprocess, "run", replaced)
    with pytest.raises(ValueError, match="worker_mismatch"):
        selector.route(b"{}\n", app.parent, orig.stem[-64:], trial.stem[-64:])


@pytest.mark.parametrize("other", ["f" * 63, "f" * 64, "A" * 64, "0" * 63 + "!", None])
def test_distinct_digests_required(other, selector):
    with pytest.raises(ValueError):
        selector._validate_pins("f" * 64, other)


@pytest.mark.skipif(os.name != "posix", reason="POSIX private mode")
def test_no_symlinks_or_shared_worker(pair):
    app, orig, trial = pair
    orig.chmod(0o644)
    assert run(app, b"{}\n") == REJECT
    real = trial.rename(app.parent / "elsewhere")
    trial.symlink_to(real)
    assert run(app, frame()) == REJECT
