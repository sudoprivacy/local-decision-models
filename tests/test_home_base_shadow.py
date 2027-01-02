from dataclasses import replace
from shutil import copytree

import home_base_shadow as lab
import pytest
import torch

from ldm.home_base import Device, Room

ROOM = Room("小厅", (Device("边灯", "lamp"), Device("顶灯", "lamp"), Device("帘子", "curtain")))
KEYS = lab.Keys(*(str(i) * 64 for i in range(6)))
TEXT = "打开边灯和顶灯"
WINNERS = ("pair", "on", "direct", "now", "pair", "on", "combined")


class Head(torch.nn.Module):
    def forward(self, hidden, logits, meta):
        return hidden

    def _readout_positions(self, index, meta, length, device):
        return torch.as_tensor(index), torch.ones(len(index), dtype=torch.long)


def inputs(tmp_path, negative=False):
    sources = tuple({} for _ in lab.LAYOUT)
    for i, name, file, key in lab._schema(KEYS):
        vec = torch.zeros(lab.WIDTH[i] * 3, dtype=torch.float64)
        bias = 1.0 if name == WINNERS[i] else -1.0
        if negative and i == 6:
            bias = -1.0
        h = lab.eq.ridge.Readout(vec, vec.clone(), bias, key)
        b = lab.pack.serialize(h)
        p = tmp_path / file
        p.write_bytes(b)
        sources[i][name] = (p, lab.sha(b))
    return sources


def prepare(tmp_path, neg=False):
    sources = inputs(tmp_path, neg)
    root = tmp_path / "private"
    digest = lab.export(root, KEYS, sources)
    return root, digest, lab.load(root, digest=digest, base_digest=KEYS.base)


def scoring(head, calls):
    def score(batch):
        calls.append(len(batch))
        n = len(batch)
        sizes = [len(q["options"]) for _, q in batch]
        head(torch.ones(n, 2, 3), torch.zeros(n, 2, 7), dict(n_options=sizes, record_index=list(range(n))))
        return [[1 / k] * k for k in sizes], 7

    return score


@pytest.mark.parametrize("neg", [True, False])
def test_single_forward_and_frozen_readouts(tmp_path, neg):
    root, digest, runner = prepare(tmp_path, neg)
    assert len(list(root.iterdir())) == 43
    head = Head()
    calls = []
    ask = runner.bind(base_digest=KEYS.base, head=head, score=scoring(head, calls))
    result = ask(ROOM, TEXT)
    assert calls == [4] and not head._forward_pre_hooks
    assert result["mode"] == "advice" and result["inference_ms"] == 7
    assert not any(result[k] for k in ("executed", "scheduled", "cloud"))
    assert result["route"] == ("stop" if neg else "write")
    assert result["steps"] == (() if neg else (("边灯", "on"), ("顶灯", "on")))
    assert ask(ROOM, "请开边灯和顶灯")["binding"] != result["binding"]
    assert ask(ROOM, "开启边灯")["route"] == "stop"
    assert calls == [4, 4, 3]
    with pytest.raises(ValueError):
        ask(ROOM, "开灯")
    with pytest.raises(ValueError):
        runner.bind(base_digest=KEYS.plan, head=head, score=scoring(head, calls))
    with pytest.raises(ValueError):
        runner.replay(ROOM, TEXT, (digest, torch.ones(4, 3)))
    with pytest.raises(FileExistsError):
        lab.export(root, KEYS, inputs(tmp_path))


def test_independent_pins_and_modified_checkpoint(tmp_path):
    root, digest, _ = prepare(tmp_path)
    for a, b in ((KEYS.scope, KEYS.base), (digest, KEYS.lamps)):
        with pytest.raises(ValueError):
            lab.load(root, digest=a, base_digest=b)
    # A loaded safetensors checkpoint stays memory-mapped on Windows.
    root = copytree(root, tmp_path / "altered")
    p = root / "bank-4-0.safetensors"
    p.write_bytes((root / "bank-4-1.safetensors").read_bytes())
    with pytest.raises(ValueError):
        lab.load(root, digest=digest, base_digest=KEYS.base)


@pytest.mark.parametrize("fault", ["wrong_scope", "other_keys", "missing"])
def test_no_manifest_on_incomplete_input(tmp_path, fault):
    sources = inputs(tmp_path)
    keys = KEYS
    if fault == "wrong_scope":
        sources[4]["one"] = sources[4]["pair"]
    elif fault == "other_keys":
        keys = replace(KEYS, base=KEYS.plan)
    else:
        del sources[3]["now"]
    with pytest.raises(ValueError):
        lab.export(tmp_path / "out", keys, sources)
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_reject_unexpected_content(tmp_path):
    root, digest, _ = prepare(tmp_path)
    (root / "extra").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="unexpected_shadow_files"):
        lab.load(root, digest=digest, base_digest=KEYS.base)
