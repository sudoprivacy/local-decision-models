"""Verify the GPU job contract on CPU. No test starts a real trainer."""

import hashlib
import json
from argparse import Namespace
from pathlib import Path

import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_train

    return home_base_train


@pytest.fixture
def frozen(module, tmp_path):
    from home_base_prepare import prepare

    m = module
    src = {
        "rooms": [
            {"name": "第一间", "devices": [{"name": "A灯", "kind": "lamp"}]},
            {"name": "第二间", "devices": [{"name": "B灯", "kind": "lamp"}]},
        ],
        "train": [
            {"room": "第一间", "text": "打开A灯", "labels": ["one", "on"]},
            {"room": "第一间", "text": "调低A灯到50%", "labels": ["one", "brightness:50"]},
        ],
        "held": [{"room": "第二间", "text": "等一等再开B灯", "labels": ["mentor", "stop"]}],
    }
    files, manifest = prepare(src, 55)
    adapter = tmp_path / "parent"
    model = tmp_path / "model"
    adapter.mkdir()
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen3_5"}', "utf8")
    hashes = {}
    for f in m.FILES:
        (adapter / f).write_bytes(f.encode())
        hashes[f] = hashlib.sha256(f.encode()).hexdigest()
    for f, b in [
        ("train.jsonl", files["train.jsonl"]),
        ("manifest.json", m.encoded(manifest)),
        ("receipt.json", m.encoded({"candidate": hashes})),
    ]:
        (tmp_path / f).write_bytes(b)
    return Namespace(
        adapter=adapter,
        model=model,
        out=tmp_path / "new",
        manifest=tmp_path / "manifest.json",
        train=tmp_path / "train.jsonl",
        receipt=tmp_path / "receipt.json",
        digest=m.sha(m.encoded(manifest)),
        check_only=True,
    )


def test_check_only_and_mismatched_content(module, frozen):
    m = module
    assert m.run(frozen) == {"steps": 1, "rows": 4, "trained": False}
    assert not frozen.out.exists()
    blob = frozen.train.read_bytes()
    frozen.train.write_bytes(blob + b"\n")
    with pytest.raises(ValueError, match="training_input"):
        m.run(frozen)
    frozen.train.write_bytes(blob)
    (frozen.adapter / m.FILES[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="candidate_mismatch"):
        m.run(frozen)


@pytest.mark.parametrize("n", [0, 1, 3, 5, 324])
def test_no_truncation_or_implicit_epochs(module, frozen, n):
    m = module
    row = frozen.train.read_bytes().splitlines(keepends=True)[0]
    data = row * n
    raw = json.loads(frozen.manifest.read_bytes())
    raw["files"]["train.jsonl"] = m.sha(data)
    raw["rows"] = n
    manifest = m.encoded(raw)
    with pytest.raises(ValueError, match="whole_optimizer"):
        m.training_data(manifest, m.sha(manifest), data)


def test_splits_and_update_arguments(module, frozen, monkeypatch):
    m = module
    monkeypatch.setenv("HOME_OPTION_ORDER", "1")
    env = m.training_env(frozen.out)
    assert env["HF_HUB_OFFLINE"] == "1" and env["MKL_NUM_THREADS"] == "1" and "HOME_OPTION_ORDER" not in env
    cmd = m.command(frozen.model, frozen.adapter, frozen.out / "candidate", 80)
    assert (
        cmd[cmd.index("--max_steps") + 1] == "80"
        and cmd[cmd.index("--gradient_accumulation_steps") + 1] == "4"
    )
    assert (
        cmd[cmd.index("--dataset") + 1] == "home_pilot_train"
        and cmd[cmd.index("--split_dataset_ratio") + 1] == "0"
    )
    assert all("held.private" not in arg and "answers.private" not in arg for arg in cmd)


def test_constrained_resources(module, tmp_path):
    for quota, mem, good in [
        ("max 100000", "16777216", False),
        ("200000 100000", "16777216", False),
        ("100000 100000", "max", False),
        ("100000 100000", str(25 * 2**30), False),
        ("100000 100000", str(24 * 2**30), True),
    ]:
        (tmp_path / "cpu.max").write_text(quota, "ascii")
        (tmp_path / "memory.max").write_text(mem, "ascii")
        if good:
            module.validate_limits(tmp_path)
        else:
            with pytest.raises(RuntimeError):
                module.validate_limits(tmp_path)


def test_receipt_only_for_complete_run(module, frozen, monkeypatch):
    m = module
    frozen.check_only = False
    monkeypatch.setattr(m.sys, "platform", "linux")
    monkeypatch.setattr(m.os, "nice", lambda value: 12, raising=False)
    monkeypatch.setattr(m.os, "umask", lambda _: None)
    monkeypatch.setattr(m, "validate_limits", lambda: None)

    def fake(cmd, job):
        assert not (job / "training.json").exists()
        assert (job / "data/train.jsonl").read_bytes() == frozen.train.read_bytes()
        assert (job / "data/test.jsonl").read_bytes() == (job / "data/validation.jsonl").read_bytes() == b""
        cp = job / "candidate/test/checkpoint-1"
        cp.mkdir(parents=True)
        for name in m.FILES:
            (cp / name).write_bytes(("new" + name).encode())

    monkeypatch.setattr(m, "train_process", fake)
    monkeypatch.setattr(m, "compare", lambda *args: {"synthetic": True})
    result = m.run(frozen)
    receipt = json.loads((frozen.out / "training.json").read_bytes())
    assert (
        result["trained"] and receipt["steps"] == 1 and receipt["inputs"]["manifest_sha256"] == frozen.digest
    )
    m.checked_adapter(frozen.out / receipt["checkpoint"], receipt)
    with pytest.raises(ValueError, match="new_private_output_required"):
        m.run(frozen)
    frozen.out = frozen.out.parent / "second"

    def fail(*args):
        raise RuntimeError("did_not_finish")

    monkeypatch.setattr(m, "train_process", fail)
    with pytest.raises(RuntimeError, match="did_not_finish"):
        m.run(frozen)
    assert not (frozen.out / "training.json").exists()
