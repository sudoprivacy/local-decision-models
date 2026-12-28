"""Smoke tests for the isolated proposal runner. All fixtures are synthetic."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_scope_trial

    return home_base_scope_trial


def bundle(m, root):
    adapter = {"adapter": "private fixture"}
    config = dict(format=m.VERSION, heads={}, adapter=adapter)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(125)
        for name in m.HEADS:
            design = m.sha(name.encode())
            chars = tuple(sorted("零一二三四五六七八九"))
            if name == "omission":
                model = m.spans.spans.Tagger(chars).eval()
                raw = m.spans.serialize(model, design=design, chars=chars)
            else:
                model = m.roles.roles.RoleHead(chars)
                meta = dict(
                    design=design,
                    version=m.roles.numbers.VERSION + (".revision" if name == "revision" else ""),
                    vocab=m.sha(m.encoded(chars)),
                )
                raw = save(model.state_dict(), metadata=meta)
            (root / (name + ".safetensors")).write_bytes(raw)
            config["heads"][name] = dict(design=design, chars=chars, ckpt=m.sha(raw))
    data = m.encoded(config)
    (root / "heads.json").write_bytes(data)
    return m.sha(data), adapter


def test_manifest_binds_heads_and_original_adapter(m, tmp_path):
    digest, adapter = bundle(m, tmp_path)
    heads = m.load_heads(tmp_path, digest, adapter)
    assert heads.keys() == set(m.HEADS)
    assert heads["revision"].revision_only and not heads["scope"].revision_only
    assert all(not model.training for model in heads.values())
    with pytest.raises(ValueError, match="manifest_mismatch"):
        m.load_heads(tmp_path, "9" * 64, adapter)
    with pytest.raises(ValueError, match="wrong_9b_adapter"):
        m.load_heads(tmp_path, digest, {})
    (tmp_path / "revision.safetensors").write_bytes((tmp_path / "scope.safetensors").read_bytes())
    with pytest.raises(ValueError, match="checkpoint_mismatch"):
        m.load_heads(tmp_path, digest, adapter)


def test_manifest_rejects_extra_head_duplicate_keys_and_incomplete_report(m, tmp_path):
    bundle(m, tmp_path)
    orig = (tmp_path / "heads.json").read_bytes()
    data = json.loads(orig)
    with pytest.raises(ValueError, match="noncanonical"):
        m._metadata(b'{"format":"duplicate",' + orig[1:])
    data["heads"]["other"] = data["heads"]["scope"]
    with pytest.raises(ValueError, match="invalid_trial"):
        m._metadata(m.encoded(data))
    del data["heads"]["other"]
    del data["heads"]["scope"]["design"]
    with pytest.raises(ValueError, match="head_metadata"):
        m._metadata(m.encoded(data))


def test_old_lamp_only_training_does_not_prove_turn_supervision(m):
    from home_base_lamp_groups import VERSION

    with pytest.raises(ValueError, match="adapter_schema_mismatch"):
        m.check_schema({"inputs": {"schema": VERSION}}, lamp_groups=True, turn_review=True)


def test_one_blind_batch_no_oracle_selection(m, tmp_path):
    digest, adapter = bundle(m, tmp_path)
    heads = m.load_heads(tmp_path, digest, adapter)
    record = dict(
        room="展区",
        text="查询展灯是否开启",
        snapshot={"devices": [dict(label="展灯", product_type=3, state={})]},
    )
    labels = ("read", "status", "observe")
    room = m.roles.from_snapshot(record["room"], record["snapshot"])
    queries = m.roles.turn.questions(room, record["text"])
    calls = []

    def score(rows):
        assert [(q["state"], q["question"]) for q in queries] == rows
        calls.append(1)
        return [[float(x == y) for x in q["codes"]] for q, y in zip(queries, labels, strict=True)], 18

    receipt = m.submit(record, score, heads)
    assert calls == [1]
    assert not receipt["scope_checked"] and not receipt["revision_checked"]
    assert receipt["plan"]["route"] == "read" and not receipt["plan"]["executed"]
    assert receipt["plan"]["steps"] == [{"device": "展灯", "operation": "status"}]
    assert "plans" not in receipt and "labels" not in receipt
