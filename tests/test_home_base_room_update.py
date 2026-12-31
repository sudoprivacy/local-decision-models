"""A pair update must preserve the original room checks and single scoring pass."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from safetensors.torch import load, save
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


@pytest.fixture
def example(prepared, pair):
    import home_base_room_update as update

    kit, model, root, parent, checks = package(prepared, pair)
    pin = kit.seal(model, root, parent, checks)
    original = update._original(root, pin)
    parts = {}
    for i, (name, reviewers) in enumerate(update._PARTS.items()):
        tensors = load(original)
        for prefix in reviewers:
            tensors[prefix + ".embed.weight"][1, 0] += (i + 1) * 0.035
        raw = save(tensors)
        parts[name] = raw, kit.sha(raw)
    return update, model, root, pin, original, parts


def test_seal_and_verify_without_changing_parent(example, tmp_path, monkeypatch, capsys):
    u, model, root, pin, original, parts = example
    path = tmp_path / "delta"
    common = ["--model", str(model), "--bundle", str(root), "--update", str(path), "--digest"]
    argv = ["program", "seal", *common, pin]
    for name, (raw, digest) in parts.items():
        variant = tmp_path / name
        variant.write_bytes(raw)
        argv.extend(["--" + name, str(variant), digest])
    monkeypatch.setattr(sys, "argv", argv)
    u.main()
    digest = u.sha(path.read_bytes())
    expected = dict(format=u.VERSION, parent=pin, digest=digest, mode="advice", device_commands=0)
    assert json.loads(capsys.readouterr().out) == expected
    assert path.stat().st_size < len(original)
    with pytest.raises(SystemExit):
        u.main()
    assert u.sha(path.read_bytes()) == digest
    monkeypatch.setattr(sys, "argv", ["program", "verify", *common, digest])
    u.main()
    assert json.loads(capsys.readouterr().out) == expected
    assert u._original(root, pin) == original
    assert u.kit.verify(model, root, pin)["digest"] == pin


def test_refuse_bad_layers_or_foreign_artifacts_before_loading(example, tmp_path, monkeypatch):
    u, model, root, pin, raw, parts = example
    monkeypatch.setattr(u.contact.base.replay, "runtime", lambda *_: pytest.fail("unexpected 9B load"))
    with pytest.raises(ValueError, match="incomplete_update"):
        u.pack(pin, raw, {k: v for k, v in parts.items() if k != "verifier"})
    with pytest.raises(ValueError, match="digest_mismatch"):
        u.pack(pin, raw, dict(parts, direction=(parts["direction"][0], "a" * 64)))
    other = load(parts["direction"][0])
    other["channel_direction.embed.weight"][1, 0] += 0.4
    bad = save(other)
    with pytest.raises(ValueError, match="unexpected_reviewer_changes"):
        u.pack(pin, raw, dict(parts, direction=(bad, u.sha(bad))))
    payload = u.pack(pin, raw, parts)
    path = tmp_path / "update"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="digest_mismatch"):
        u.load(model, root, pin, path)
    foreign = u.pack("a" * 64, raw, parts)
    missing = load(payload)
    missing.pop("direction/power.embed.weight")
    added = dict(load(payload), unknown=load(payload)["binding"])
    same = dict(load(payload))
    same["direction/power.embed.weight"] = load(raw)["power.embed.weight"]
    for data, reason in [
        (foreign, "wrong_parent_or_runtime"),
        (save(missing), "invalid_update_layer"),
        (save(added), "extra_update_layer"),
        (save(same), "missing_reviewer_change"),
    ]:
        path.write_bytes(data)
        with pytest.raises(ValueError, match=reason):
            u.load(model, root, u.sha(data), path)


def test_original_batch_once_and_only_named_pair_uses_update(example, tmp_path, monkeypatch):
    u, model, root, pin, raw, parts = example
    path = tmp_path / "update"
    payload = u.pack(pin, raw, parts)
    path.write_bytes(payload)
    loads, calls, reviews = [], [], []
    rec = record()
    rec["snapshot"]["devices"].append(dict(label="乙灯", product_type=3, state={}))

    def runtime(*args):
        loads.append(args)

        def score(rows):
            qs = u.kit.room.replay.questions(rec, final_state=True)
            assert rows == [(q["state"], q["question"]) for q in qs]
            calls.append(rec["text"])
            return [
                [float(c == ("hold" if i == len(qs) - 1 else "stop")) for c in q["codes"]]
                for i, q in enumerate(qs)
            ], 7

        return score

    original = u._selector

    def inspect(*args):
        choose = original(*args)

        def select(record, trace):
            reviews.append(record["text"])
            return choose(record, trace)

        return select

    monkeypatch.setattr(u, "_selector", inspect)
    monkeypatch.setattr(u.contact.base.replay, "runtime", runtime)
    submit = u.load(model, root, u.sha(payload), path)
    texts = ["打开甲灯，乙灯别动", "打开乙灯", "甲灯亮度调到30%，乙灯关掉", "打开甲灯，乙灯别动"]
    for text in texts:
        rec["text"] = text
        before = deepcopy(rec)
        result = submit(rec)
        plan = result.receipt["plan"]
        assert plan["mode"] == "advice" and plan["executed"] is False
        assert plan["inference_ms"] == 7 and result.timing is None
        assert rec == before
    assert len(loads) == 1 and calls == texts and reviews == [texts[0], texts[-1]]


@pytest.mark.parametrize("options", [False, True])
def test_projected_group_stays_on_original_reviewer(options, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_set_session as groups

    rec = record()
    rec["snapshot"]["devices"] = [dict(label=f"灯带{i}", product_type=3, state={}) for i in (1, 2)]

    def branch(name):
        def submit(logical):
            raise RuntimeError(name)

        return lambda score: submit

    submit = groups.build(
        branch("parent"), None, room_options=options, individual_factory=branch("individual")
    )
    for text, name in [("打开所有灯带", "parent"), ("打开灯带1，灯带2不动", "individual")]:
        rec["text"] = text
        with pytest.raises(RuntimeError, match=name):
            submit(rec, rec)
