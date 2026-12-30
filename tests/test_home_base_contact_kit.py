"""Offline serialization and selection invariants with synthetic weights only."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch


@pytest.fixture
def contact(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contact_kit as kit

    core = kit.base
    vocab = tuple(sorted("零一二三四五六七八九合闸"))

    def model(cls):
        return cls(vocab).eval()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3621)
        heads = {name: model(kind) for name, kind in core._HEADS.items()}
        heads["revision"].revision_only = True
        original = dict(
            heads=heads,
            referee=model(core.roles.RoleHead),
            power=model(core.effects.EffectsHead),
            **{name: tuple(model(cls) for _ in range(3)) for name, cls in core._PANELS.items()},
        )
        inputs = dict(
            models=original,
            contact_scope=tuple(model(core.roles.RoleHead) for _ in range(2)),
            paired_place=tuple(model(core.spans.Tagger) for _ in range(3)),
            omission=model(core.spans.Tagger),
            contact_effects=model(core.effects.EffectsHead),
        )
    receipt = dict(
        schema=core.preview.turn.VERSION,
        candidate={name: str(i) * 64 for i, name in enumerate(core.replay.FILES)},
    )
    return kit, receipt, inputs


def test_contact_model_cannot_load_with_different_adapter_or_format(contact, monkeypatch, tmp_path):
    kit, receipt, inputs = contact
    raw = kit.pack(receipt, **inputs)
    digest = kit.sha(raw)
    changed = deepcopy(receipt)
    changed["candidate"]["scoring_head.safetensors"] = "b" * 64
    monkeypatch.setattr(
        kit.base.replay, "runtime", lambda *args: pytest.fail("before network initialization")
    )
    for data, d, rec in [(raw + b"x", digest, receipt), (raw, digest, changed)]:
        with pytest.raises(ValueError, match="untrusted_contact|unmatched_review"):
            kit.local(tmp_path / "base", tmp_path / "ad", rec, data, d)
    old = kit.base.pack(receipt, **inputs["models"])
    with pytest.raises(ValueError, match="unmatched_review"):
        kit.restore(old, kit.sha(old), receipt)
    with pytest.raises(ValueError, match="unmatched_review"):
        kit.base.restore(raw, digest, receipt)


@pytest.mark.parametrize(
    "issue", ["missing", "duplicate", "nan", "short", "direction", "role", "shape", "extra"]
)
def test_check_specialist_tensors_and_metadata(contact, issue):
    kit, receipt, inputs = contact
    if issue == "duplicate":
        inputs["contact_scope"] = (inputs["contact_scope"][0],) * 2
    elif issue == "direction":
        inputs["contact_effects"] = deepcopy(inputs["models"]["power"])
    elif issue == "short":
        inputs["paired_place"] = inputs["paired_place"][:2]
    elif issue == "role":
        inputs["contact_scope"][1].revision_only = True
    else:
        data = kit.load(kit.pack(receipt, **inputs))
        key = "channel_omission.embed.weight"
        if issue == "missing":
            del data["channel_scope_0.vocab"]
        elif issue == "nan":
            data[key].fill_(float("nan"))
        elif issue == "extra":
            data["unknown"] = torch.tensor(1)
        else:
            data[key] = data[key][1:]
        raw = kit.base.save(data)
        with pytest.raises(ValueError, match="review_layer|vocabulary"):
            kit.restore(raw, kit.sha(raw), receipt)
        return
    with pytest.raises(ValueError):
        kit.pack(receipt, **inputs)


def test_preserve_all_models_and_run_one_batch_per_request(contact, monkeypatch, tmp_path):
    kit, receipt, inputs = contact
    rng = torch.random.get_rng_state()
    raw = kit.pack(receipt, **inputs)
    loaded = kit.restore(raw, kit.sha(raw), receipt)
    assert torch.equal(rng, torch.random.get_rng_state())
    for name in ("contact_effects", "contact_scope", "paired_place", "omission"):
        for a, b in zip(
            (inputs[name] if type(inputs[name]) is tuple else [inputs[name]]),
            (loaded[name] if type(loaded[name]) is tuple else [loaded[name]]),
            strict=True,
        ):
            assert a.lookup == b.lookup and not b.training
            assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    traces = []

    def score(rows):
        traces.append(rows)
        return [
            [int(k == code) for k in item["codes"]]
            for item, code in zip(questions, ["stop"] * (len(rows) - 1) + ["hold"], strict=True)
        ], 1

    monkeypatch.setattr(kit.base.replay, "runtime", lambda *args: score)
    preview = kit.local(tmp_path / "base", tmp_path / "ad", receipt, raw, kit.sha(raw))
    record = dict(
        room="试验间",
        registered_rooms=["试验间"],
        snapshot=dict(
            devices=[
                dict(label=name, product_type=kind, state=dict(channel_power={"1": False, "2": False}))
                for name, kind in [("东键", 13), ("西闸", 7)]
            ]
        ),
    )
    for text, paired in [("东键第1路断开，西闸第1路接通。都不用动了", True), ("东键第一路先不用做", False)]:
        source = record | dict(text=text)
        room = kit.base.preview.review.place.channel._input(source)
        questions = kit.base.preview.turn.questions(room, text)
        out = preview(source)
        assert traces[-1] == [(z["state"], z["question"]) for z in questions]
        assert out["trial"] == kit.preview.SCOPE_VERSION and out["paired_contacts"] is paired
        assert out["plan"]["executed"] is False and out["plan"]["route"] == "stop"
        assert not out["plan"]["steps"]
    assert len(traces) == 2


@pytest.fixture
def planner(contact, tmp_path):
    import home_base_bundle as bundle
    import home_base_lamp_groups as groups
    import home_base_turn as turn

    from ldm import home_base

    kit, _, models = contact
    nf4 = tmp_path / "nf4"
    adapter = tmp_path / "candidate"
    nf4.mkdir()
    adapter.mkdir()
    paths = {
        "config.json": bundle.encoded({"model_type": "qwen3_5"}),
        "model.safetensors.index.json": bundle.encoded(dict(weight_map=dict(layer="part.safetensors"))),
        "part.safetensors": b"synthetic weights",
        "tokenizer.json": b"{}",
    }
    for name, content in paths.items():
        (nf4 / name).write_bytes(content)
    for name in bundle.core.FILES:
        (adapter / name).write_bytes(name.encode())
    (adapter / "optimizer.pt").write_bytes(b"exclude me")
    manifest = tmp_path / "source.json"
    manifest.write_bytes(
        bundle.encoded(
            dict(
                version=turn.VERSION,
                source=bundle.digest(home_base.__file__),
                turn_review_source=bundle.digest(turn.__file__),
                lamp_groups_source=bundle.digest(groups.__file__),
                joint_supervision=True,
                rows=8,
                no_overlap=True,
                files={"train.jsonl": "2" * 64},
            )
        )
    )
    record = dict(
        steps=2,
        private="do not include",
        candidate={name: bundle.digest(adapter / name) for name in bundle.core.FILES},
        inputs=dict(
            schema=turn.VERSION,
            accumulation=4,
            manifest_sha256=bundle.digest(manifest),
            train_sha256="2" * 64,
            plugin_sha256=bundle.digest(bundle.ROOT / "scripts/home_swift_plugin.py"),
            model_config_sha256=bundle.digest(nf4 / "config.json"),
        ),
    )
    receipt = tmp_path / "trained.json"
    receipt.write_bytes(bundle.encoded(record))
    reviews = tmp_path / "reviewers.safetensors"
    reviews.write_bytes(kit.pack(record, **models))
    dest = tmp_path / "planner"
    args = (nf4, adapter, receipt, manifest, reviews, bundle.digest(reviews), dest)
    return bundle, args


def test_one_digest_offline_planner(planner, monkeypatch, tmp_path):
    import json

    app, args = planner
    model, *_, dest = args
    result = app.build(*args)
    assert result["reviewers"] == 21 and result["device_commands"] == 0
    pin = result["digest"]
    assert app.verify(model, dest, pin) == result
    assert not list(dest.rglob("*.pt"))
    assert set(json.loads((dest / "core" / "receipt.json").read_bytes())) == {"schema", "candidate"}
    src = tmp_path / "batch.jsonl"
    out = tmp_path / "result.jsonl"
    rec = dict(
        room="样板房",
        registered_rooms=["样板房"],
        snapshot=dict(devices=[dict(label="甲灯", product_type=3, state=dict(power=False))]),
        text="别开甲灯了",
    )
    src.write_bytes((app.encoded(rec) + b"\n") * 2)
    calls = []

    def fake(root, adapter, receipt):
        calls.append((root, adapter))

        def score(rows):
            room = app.contact.preview.base.review.place.channel._input(rec)
            qs = app.contact.preview.base.turn.questions(room, rec["text"])
            assert rows == [(row["state"], row["question"]) for row in qs]
            return [
                [float(k == code) for k in z["codes"]]
                for z, code in zip(qs, ["stop", "stop", "hold"], strict=True)
            ], 2

        return score

    monkeypatch.setattr(app.contact.base.replay, "runtime", fake)
    assert app.replay(model, dest, pin, src, out)["proposals"] == 2
    assert calls == [(model, dest / "core" / "adapter")]
    for line in out.read_bytes().splitlines():
        plan = json.loads(line)["plan"]
        assert plan["route"] == "stop" and plan["executed"] is False and not plan["steps"]
    with pytest.raises(ValueError, match="new_private_result"):
        app.replay(model, dest, pin, src, out)
    src.write_bytes(app.encoded(rec) + b'\n{"text":"a","text":"b"}')
    failed = tmp_path / "partial"
    with pytest.raises(ValueError, match="duplicate_field"):
        app.replay(model, dest, pin, src, failed)
    assert not failed.exists()


@pytest.mark.parametrize(
    "fault", ["digest", "code", "tokenizer", "shard", "index", "extra", "review", "head"]
)
def test_planner_fails_before_loading_engine(planner, monkeypatch, fault):
    app, args = planner
    model, *_, dest = args
    pin = app.build(*args)["digest"]
    monkeypatch.setattr(app.contact.base.replay, "runtime", lambda *a: pytest.fail("engine started"))
    if fault == "digest":
        pin = "a" * 64
    elif fault == "code":
        monkeypatch.setattr(app, "_runtime", lambda: {"changed": "0" * 64})
    else:
        where = dict(
            tokenizer=model / "tokenizer.json",
            shard=model / "part.safetensors",
            index=model / "model.safetensors.index.json",
            extra=dest / "other.bin",
            review=dest / "review.safetensors",
            head=dest / "core" / "adapter" / "scoring_head.safetensors",
        )[fault]
        where.write_bytes(b'{"weight_map":{"a":"../part.safetensors"}}' if fault == "index" else b"changed")
    with pytest.raises(ValueError):
        app.load(model, dest, pin)


def test_planner_rejects_untrusted_reviews_without_publishing_marker(planner):
    app, args = planner
    with pytest.raises(ValueError, match="untrusted"):
        app.build(*args[:-2], "a" * 64, args[-1])
    assert not args[-1].exists()


@pytest.fixture
def single_change(contact):
    import home_base_review_delta as delta

    kit, receipt, inputs = contact
    parent = kit.pack(receipt, **inputs)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(403)
        head = kit.base.spans.Tagger(tuple(sorted("三二分钟"))).eval()
    inputs["models"]["heads"]["omission"] = head
    candidate = kit.pack(receipt, **inputs)
    part = delta.make(parent, kit.sha(parent), candidate, kit.sha(candidate), receipt, name="omission")
    return delta, receipt, parent, candidate, part


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("", None),
        ("unrelated", "wrong_revision_parent"),
        ("same_adapter", "expected_joint_adapter_update"),
        ("same_head", "expected_joint_adapter_update"),
        ("runtime", "revision_training_environment_changed"),
        ("missing", "revision_training_environment_changed"),
        ("untouched", "unchanged_revision_model"),
        ("another", "changed_other_reviewer"),
        ("wrong_pin", "untrusted_contact_weights"),
    ],
)
def test_verify_joint_revision_update(contact, fault, reason):
    import home_base_review_delta as delta

    kit, old, inputs = contact
    old["inputs"] = dict(model_config_sha256="a" * 64, plugin_sha256="b" * 64)
    parent = kit.pack(old, **inputs)
    new = deepcopy(old)
    new["parent"] = old["candidate"].copy()
    if fault != "same_adapter":
        new["candidate"]["adapter_model.safetensors"] = "c" * 64
    if fault != "same_head":
        new["candidate"]["scoring_head.safetensors"] = "d" * 64
    if fault == "unrelated":
        new["parent"]["adapter_model.safetensors"] = "f" * 64
    if fault == "runtime":
        new["inputs"]["plugin_sha256"] = "e" * 64
    if fault == "missing":
        del new["inputs"]["model_config_sha256"]
    with torch.no_grad():
        if fault != "untouched":
            inputs["models"]["heads"]["revision"].choice[-1].bias[1] += 1
        if fault == "another":
            inputs["models"]["heads"]["scope"].choice[-1].bias[1] += 1
    child = kit.pack(new, **inputs)
    args = parent, kit.sha(parent), old, child, kit.sha(parent if fault == "wrong_pin" else child), new
    if reason:
        with pytest.raises(ValueError, match=reason):
            delta.verify_revision_successor(*args)
    else:
        assert delta.verify_revision_successor(*args) == dict(
            unchanged_reviewers=20, updated_reviewer="revision", device_commands=0
        )
        # This audit is not a cross-adapter delta mechanism.
        with pytest.raises(ValueError, match="unmatched_review_weights"):
            delta.make(parent, kit.sha(parent), child, kit.sha(child), old, name="revision")


def test_reviewer_delta_preserves_full_bytes_and_vocab(single_change):
    d, receipt, parent, candidate, part = single_change
    assert 0 < len(part) < len(parent)
    assert set(k.split(".")[0] for k in d.load(part)) == {"omission"}
    assert (
        d.apply(parent, d.sha(parent), part, d.sha(part), d.sha(candidate), receipt, name="omission")
        == candidate
    )


@pytest.fixture
def delayed_room(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_duration as duration

    def prepare(text, route="write"):
        request = dict(
            room="茶室",
            registered_rooms=["茶室"],
            text=text,
            snapshot=dict(
                devices=[
                    dict(label=name, product_type=3, state=dict(power=False)) for name in ["茶灯", "书灯"]
                ]
            ),
        )
        plan = dict(
            request_binding=duration.turns.binding(duration._input(request), text),
            mode="advice",
            executed=False,
            inference_ms=4,
            route=route,
            steps=[dict(device="茶灯", operation="off")] if route == "write" else [],
            preserve=["书灯"] if route == "write" else [],
        )
        return request, dict(plan=plan, record=duration.sha(duration.encoded(request)))

    return duration, prepare


@pytest.mark.parametrize(
    "when,decision,role,expected",
    [
        ("过九分钟", "defer", "wait", "mentor"),
        ("半分钟后", "defer", "wait", "mentor"),
        ("等５ 秒", "defer", "wait", "mentor"),
        ("十秒内", "defer", "deadline", "stop"),
        ("过九分钟", "named_now", "wait", "stop"),
        ("过两小时", "defer", "lasting", "stop"),
        ("过九分钟", None, "wait", "stop"),
    ],
)
def test_duration_check_only_hands_off_without_actions(delayed_room, when, decision, role, expected):
    d, prepare = delayed_room
    req, response = prepare(f"书灯不动，{when}关闭茶灯")
    frozen = deepcopy(response)
    calls = []

    def score(rows):
        calls.append(rows)
        codes = [d.turns.questions(d._input(req), req["text"])[-1]["codes"], list(d._ROLES)]
        assert len(rows) == 2 and all(r[0]["用户原话"] == req["text"] for r in rows)
        return [
            [float(k == v) if v is not None else 1 / len(options) for k in options]
            for options, v in zip(codes, [decision, role], strict=True)
        ], 7

    result = d.protect(lambda _: response, score)(req)
    assert response == frozen and len(calls) == 1
    assert result["plan"] == dict(frozen["plan"], route=expected, steps=[], preserve=[], inference_ms=11)


@pytest.mark.parametrize(
    "text,route",
    [
        ("关茶灯，书灯不变", "write"),
        ("帮我看看茶灯五分钟前的状态", "read"),
        ("不要过九分钟关闭茶灯，保留书灯", "stop"),
        ("等九分钟再开茶灯", "mentor"),
    ],
)
def test_duration_does_not_rescore_unrelated_or_refused_plans(delayed_room, text, route):
    d, prepare = delayed_room
    req, response = prepare(text, route)
    assert d.protect(lambda _: response, lambda _: pytest.fail("unexpected score"))(req) is response


def test_duration_never_releases_unrepresentable_or_mismatched_plans(delayed_room):
    d, prepare = delayed_room
    for text in ("等五秒再过三分钟关茶灯，书灯不动", "过一个钟头把茶灯关掉"):
        req, response = prepare(text)
        run = d.protect(lambda _: response, lambda _: pytest.fail("unsupported request"))
        plan = run(req)["plan"]
        assert plan["route"] == "stop" and not plan["steps"] and not plan["preserve"]
        response["plan"]["request_binding"] = "0" * 64
        with pytest.raises(ValueError, match="mismatched_duration_input"):
            run(req)
        response["plan"]["executed"] = True
        with pytest.raises(ValueError, match="inconsistent_duration_review"):
            run(req)


@pytest.mark.parametrize(
    "fault", ["parent", "pin", "other", "extra", "partial", "weight", "receipt", "unchanged"]
)
def test_reviewer_delta_rejects_inconsistent_artifacts(single_change, fault):
    d, receipt, parent, candidate, part = single_change
    p, q, name = d.sha(parent), d.sha(candidate), "omission"
    items = d.load(part)
    if fault == "parent":
        p = "a" * 64
    if fault == "pin":
        q = "b" * 64
    if fault == "other":
        name = "channel_omission"
    if fault == "extra":
        items["binding"] = d.load(parent)["binding"]
    if fault == "partial":
        del items["omission.vocab"]
    if fault == "weight":
        items["omission.embed.weight"].fill_(0)
    if fault == "receipt":
        receipt["candidate"]["scoring_head.safetensors"] = "f" * 64
    if fault == "unchanged":
        q = p
    part = d.kit.base._serialize(items)
    with pytest.raises(ValueError):
        d.apply(parent, p, part, d.sha(part), q, receipt, name=name)


def test_reviewer_delta_rejects_second_changed_model_and_wrong_delta_pin(single_change):
    d, receipt, parent, candidate, part = single_change
    items = d.load(candidate)
    items["channel_omission.embed.weight"].fill_(0)
    changed = d.kit.base._serialize(items)
    with pytest.raises(ValueError, match="changed_other_reviewer"):
        d.make(parent, d.sha(parent), changed, d.sha(changed), receipt, name="omission")
    with pytest.raises(ValueError, match="invalid_review_delta"):
        d.apply(parent, d.sha(parent), part, "0" * 64, d.sha(candidate), receipt, name="omission")


def test_review_delta_cli_verifies_files_before_creation(single_change, tmp_path, monkeypatch, capsys):
    import json
    import sys

    d, receipt, parent, candidate, part = single_change
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    original = tmp_path / "parent"
    updated = tmp_path / "updated"
    receipt_file = tmp_path / "private-receipt"
    delta_path = tmp_path / "part"
    result = tmp_path / "result"
    original.write_bytes(parent)
    updated.write_bytes(candidate)
    raw = json.dumps(receipt).encode()
    receipt_file.write_bytes(raw)

    def run(mode, source, dest, pin, *args):
        argv = [
            "delta",
            mode,
            "--name",
            "omission",
            "--receipt",
            str(receipt_file),
            "--receipt-sha256",
            pin,
            "--parent",
            str(original),
            "--parent-sha256",
            d.sha(parent),
            "--updated-sha256",
            d.sha(candidate),
            "--input",
            str(source),
            "--output",
            str(dest),
            *args,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        d.main()
        return json.loads(capsys.readouterr().out)

    for data, pin in [(raw, "0" * 64), (b'{"schema":0,' + raw[1:], None)]:
        receipt_file.write_bytes(data)
        with pytest.raises(SystemExit, match="2"):
            run("make", updated, delta_path, pin or d.sha(data))
        assert str(tmp_path) not in capsys.readouterr().err
        assert not delta_path.exists()
    receipt_file.write_bytes(raw)
    made = run("make", updated, delta_path, d.sha(raw))
    assert made["sha256"] == d.sha(part) and made["device_commands"] == 0
    assert delta_path.read_bytes() == part
    args = ("apply", delta_path, result, d.sha(raw), "--delta-sha256", d.sha(part))
    restored = run(*args)
    assert restored["sha256"] == d.sha(candidate) and result.read_bytes() == candidate
    result.write_bytes(b"existing")
    with pytest.raises(SystemExit, match="2"):
        run(*args)
    assert result.read_bytes() == b"existing"
