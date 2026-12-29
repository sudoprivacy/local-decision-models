"""Package invariants. Synthetic files here are never passed to a model."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ldm import home_base as h


@pytest.fixture
def kit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pack as m

    model, checkpoint = (tmp_path / n for n in ("nf4", "checkpoint"))
    for folder in (model, checkpoint):
        folder.mkdir()
    (model / "config.json").write_bytes(m.encoded({"model_type": "qwen3_5"}))
    for name in m.FILES:
        (checkpoint / name).write_bytes(name.encode())
    (checkpoint / "optimizer.pt").write_bytes(b"do not distribute")
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(
        m.encoded(
            dict(
                version=h.VERSION,
                source=m.digest(Path(h.__file__)),
                no_overlap=True,
                rows=8,
                files={"train.jsonl": "4" * 64},
            )
        )
    )
    receipt = tmp_path / "training.json"
    receipt.write_bytes(
        m.encoded(
            dict(
                steps=2,
                private="do not distribute",
                candidate={k: m.digest(checkpoint / k) for k in m.FILES},
                inputs=dict(
                    schema=h.VERSION,
                    manifest_sha256=m.digest(manifest),
                    train_sha256="4" * 64,
                    plugin_sha256=m.digest(m.ROOT / "scripts/home_swift_plugin.py"),
                    accumulation=4,
                    model_config_sha256=m.digest(model / "config.json"),
                ),
            )
        )
    )
    return m, (model, checkpoint, receipt, manifest, tmp_path / "kit")


def test_minimal_verified_kit(kit, monkeypatch, capsys):
    m, args = kit
    model, adapter, receipt, manifest, dest = args
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pack",
            "build",
            "--model",
            str(model),
            "--adapter",
            str(adapter),
            "--receipt",
            str(receipt),
            "--manifest",
            str(manifest),
            "--kit",
            str(dest),
        ],
    )
    m.main()
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "advice" and report["files"] == len(m.SOURCES) + len(m.FILES) + 2
    assert m.verify(model, dest, report["digest"]) == report
    assert set(json.loads((dest / "receipt.json").read_bytes())) == {"candidate"}
    assert {x.name for x in (dest / "adapter").iterdir()} == set(m.FILES)
    assert not (dest / "runtime/scripts/home_base_train.py").exists()
    with pytest.raises(ValueError, match="new_private"):
        m.build(*args)


def test_packaged_entrypoint_accepts_own_private_artifacts(kit, tmp_path):
    m, args = kit
    model, _, _, _, dest = args
    result = m.build(*args)
    source, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    device = {"label": "照度计", "product_type": 138, "state": {"illuminance_lux": 3}}
    source.write_bytes(m.encoded(dict(room="合成", text="查照度计的光照", snapshot={"devices": [device]})))
    # Isolate imports from the checkout and stub only GPU scoring.
    probe = """
import sys
sys.path[:0] = ['runtime/src', 'runtime/scripts']
import home_base_replay as app
def load(model, adapter, receipt):
    app.checked_adapter(adapter, receipt)
    return lambda rows: ([[0, 0, 1, 0, 0], [0, 1, 0, 0, 0]], 1)
app.runtime = load
app.main()
"""
    cmd = [
        sys.executable,
        "-IB",
        "-c",
        probe,
        "--model",
        str(model),
        "--adapter",
        "adapter",
        "--receipt",
        "receipt.json",
        "--input",
        str(source),
        "--output",
        str(out),
    ]
    run = subprocess.run(cmd, cwd=dest, capture_output=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == {"proposals": 1, "device_commands": 0}
    assert json.loads(out.read_bytes())["steps"] == [{"device": "照度计", "operation": "lux"}]
    assert m.verify(model, dest, result["digest"]) == result


@pytest.mark.parametrize("fault", ["model", "receipt", "source", "weights", "copy"])
def test_inconsistent_kit_has_no_completion_marker(kit, fault, monkeypatch):
    m, args = kit
    model, adapter, receipt, manifest, dest = args
    if fault == "model":
        (model / "config.json").write_bytes(b'{"model_type":"qwen3_5","x":1}')
    if fault == "weights":
        (adapter / m.FILES[0]).write_bytes(b"modified")
    if fault == "source":
        manifest.write_bytes(b" " + manifest.read_bytes())
    if fault == "receipt":
        obj = json.loads(receipt.read_bytes())
        obj["inputs"]["plugin_sha256"] = "1" * 64
        receipt.write_bytes(m.encoded(obj))
    if fault == "copy":
        monkeypatch.setattr(m.shutil, "copyfileobj", lambda src, dst, n: dst.write(b"incomplete"))
    with pytest.raises(ValueError):
        m.build(*args)
    assert not (dest / "kit.json").exists()


@pytest.mark.parametrize("fault", ["extra", "missing", "changed", "config", "digest"])
def test_refuse_changed_runtime(kit, fault):
    m, args = kit
    model, _, _, _, dest = args
    digest = m.build(*args)["digest"]
    if fault == "extra":
        (dest / "another.bin").write_bytes(b"excess")
    if fault == "missing":
        (dest / "receipt.json").unlink()
    if fault == "changed":
        (dest / "runtime" / m.SOURCES[0]).write_bytes(b"modified")
    if fault == "config":
        (model / "config.json").write_bytes(b'{"model_type":"qwen3_5","x":2}')
    if fault == "digest":
        digest = "0" * 64
    with pytest.raises(ValueError):
        m.verify(model, dest, digest)


@pytest.mark.parametrize("extra", [False, True])
def test_exception_kit_replays_offline_without_answer_keys_and_refuses_schema_swap(kit, tmp_path, extra):
    import home_base_lamp_groups as groups

    m, args = kit
    trial = m._interface(True, extra)
    options = dict(lamp_groups=True, turn_review=extra)
    model, _, receipt, manifest, dest = args
    with pytest.raises(ValueError, match="decision_code_changed"):
        m.build(*args, **options)
    manifest.write_bytes(
        m.encoded(
            json.loads(manifest.read_bytes())
            | {
                "version": trial.VERSION,
                "lamp_groups_source": m.digest(Path(groups.__file__)),
                **({"turn_review_source": m.digest(Path(trial.__file__))} if extra else {}),
            }
        )
    )
    with pytest.raises(ValueError, match="adapter_schema"):
        m.build(*args, **options)
    original = json.loads(receipt.read_bytes())
    original["inputs"].update(schema=trial.VERSION, manifest_sha256=m.digest(manifest))
    receipt.write_bytes(m.encoded(original))
    with pytest.raises(ValueError, match="decision_code_changed"):
        m.build(*args)
    report = m.build(*args, **options)
    assert report["files"] == len(m.GROUP_SOURCES) + len(m.FILES) + 2 + extra
    assert set(json.loads((dest / "receipt.json").read_bytes())) == {"candidate", "schema"}
    with pytest.raises(ValueError, match="kit_schema"):
        m.verify(model, dest, report["digest"])
    source = tmp_path / "private.jsonl"
    devices = [{"label": x, "product_type": 3, "state": {"power": True}} for x in ("甲灯", "乙灯", "丙灯")]
    devices.append({"label": "纱帘", "product_type": 6, "state": {}})
    sample = dict(room="测试间", registered_rooms=["测试间", "样板间"], snapshot={"devices": devices})
    source.write_bytes(
        b"".join(m.encoded(sample | {"text": s + "甲灯保持，其他灯关上"}) + b"\n" for s in ("", "样板间"))
    )
    out = tmp_path / "out.jsonl"
    probe = """
import sys
sys.path[:0] = ['runtime/src', 'runtime/scripts']
import home_base_replay as app
def load(model, adapter, receipt):
    app.checked_adapter(adapter, receipt)
    def score(rows):
        reviewing = '--turn-review' in sys.argv
        assert len(rows) == 2 + reviewing
        assert 'power' not in str(rows) and 'gold' not in str(rows)
        assert '乙灯' not in str(rows) and '丙灯' not in str(rows)
        opts = [q['options'] for _, q in rows]
        return [[int('其余2盏灯全部关闭电源' in s) for s in opts[0]],
                [int('保持原样' in s) for s in opts[1]]] + ([[int('其余所有灯' in s) for s in opts[2]]] if reviewing else []), 6
    return score
app.runtime = load
app.main()
"""
    cmd = [
        sys.executable,
        "-IB",
        "-c",
        probe,
        "--model",
        str(model),
        "--adapter",
        "adapter",
        "--receipt",
        "receipt.json",
        "--input",
        str(source),
        "--output",
        str(out),
    ]
    mismatch = subprocess.run(cmd, cwd=dest, capture_output=True)
    assert mismatch.returncode != 0 and b"adapter_schema_mismatch" in mismatch.stderr
    assert not out.exists()
    if extra:
        mismatch = subprocess.run(cmd + ["--lamp-groups"], cwd=dest, capture_output=True)
        assert mismatch.returncode != 0 and b"adapter_schema_mismatch" in mismatch.stderr
        assert not out.exists()
    result = subprocess.run(
        cmd + ["--lamp-groups"] + (["--turn-review"] if extra else []), cwd=dest, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"proposals": 2, "device_commands": 0}
    first, other = map(json.loads, out.read_bytes().splitlines())
    assert first["schema"] == trial.VERSION and first["executed"] is False
    assert first["preserve"] == ["甲灯"]
    assert first["steps"] == [{"device": name, "operation": "off"} for name in ["乙灯", "丙灯"]]
    assert other["route"] == "stop" and other["abstained"] == "room_conflict"
    assert other["steps"] == [] and other["executed"] is False
    assert m.verify(model, dest, report["digest"], **options) == report


def test_exception_kit_rejects_altered_question_source(kit):
    import home_base_lamp_groups as trial

    m, args = kit
    _, _, _, manifest, dest = args
    manifest.write_bytes(
        m.encoded(
            json.loads(manifest.read_bytes())
            | {
                "version": trial.VERSION,
                "lamp_groups_source": "1" * 64,
            }
        )
    )
    with pytest.raises(ValueError, match="decision_code_changed"):
        m.build(*args, lamp_groups=True)
    assert not dest.exists()


@pytest.fixture
def scope_kit(kit, tmp_path):
    import home_base_lamp_groups as groups
    import home_base_scope_trial as app
    from test_home_base_scope_trial import bundle

    m, args = kit
    turn = m._interface(True, True)
    _, _, receipt, manifest, _ = args
    metadata = json.loads(manifest.read_bytes())
    metadata.update(
        version=turn.VERSION,
        joint_supervision=True,
        lamp_groups_source=m.digest(Path(groups.__file__)),
        turn_review_source=m.digest(Path(turn.__file__)),
    )
    manifest.write_bytes(m.encoded(metadata))
    train = json.loads(receipt.read_bytes())
    train["inputs"].update(schema=turn.VERSION, manifest_sha256=m.digest(manifest))
    receipt.write_bytes(m.encoded(train))
    heads = tmp_path / "heads"
    heads.mkdir()
    bundle(app, heads)
    path = heads / "heads.json"
    path.write_bytes(m.encoded(json.loads(path.read_bytes()) | {"adapter": train["candidate"]}))
    (heads / "answers.json").write_bytes(b"do not distribute")
    flags = dict(lamp_groups=True, turn_review=True, scope_trial=True)
    return m, args, flags, dict(heads=heads, heads_sha256=m.digest(path))


def counted_fixture(scope_kit, *, duplicate=False):
    import home_base_scope_trial as app
    import torch

    m, args, flags, heads = scope_kit
    base = heads["heads"]
    manifest = base / "heads.json"
    spec = json.loads(manifest.read_bytes())
    spec["format"] = app.COUNTED_TRIAL
    with torch.random.fork_rng(devices=[]):
        for i, name in enumerate(("first", "second")):
            chars = tuple(sorted("灯甲乙"))
            torch.random.default_generator.manual_seed(17 if duplicate else 17 + i)
            model = app.spans.spans.Tagger(chars).eval()
            design = app.sha(name.encode())
            data = app.spans.serialize(model, design=design, chars=chars)
            (base / (name + ".safetensors")).write_bytes(data)
            spec["heads"][name] = dict(design=design, chars=chars, ckpt=app.sha(data))
    manifest.write_bytes(m.encoded(spec))
    return m, args, dict(flags, counted_pair=True), dict(heads, heads_sha256=m.digest(manifest))


def test_counted_pack_requires_all_distinct_heads(scope_kit):
    m, args, flags, heads = scope_kit
    with pytest.raises(ValueError, match="invalid_trial_format"):
        m.build(*args, counted_pair=True, **flags, **heads)
    m, args, flags, heads = counted_fixture(scope_kit, duplicate=True)
    with pytest.raises(ValueError, match="repeated_detector"):
        m.build(*args, **flags, **heads)
    assert not args[-1].exists()


def test_counted_preview_loads_verified_local_kit_only(scope_kit, monkeypatch):
    import home_base_counted_pair as pair
    import home_base_counted_preview as preview
    import home_base_pair_inventory as inv

    m, args, flags, heads = counted_fixture(scope_kit)
    model, *_, dest = args
    report = m.build(*args, **flags, **heads)
    calls = []
    text = "筒灯和灯带1开着吗"

    def load(base, adapter, receipt):
        assert base == model and adapter == dest / "adapter"
        assert receipt["trial"] == preview.trial.COUNTED_TRIAL

        def score(rows):
            calls.append(rows)
            batch = pair.questions(preview.ROOM, text)
            assert rows == [(q["state"], q["question"]) for q in batch]
            return [
                [float(c == v) for c in q["codes"]]
                for q, v in zip(batch, ("read", "status", "status", "observe"), strict=True)
            ], 9

        return score

    monkeypatch.setattr(preview.trial, "runtime", load)
    with pytest.raises(ValueError, match="digest_mismatch"):
        preview.load(model, dest, "0" * 64, version=inv.VERSION)
    planner = preview.load(model, dest, report["digest"], version=inv.VERSION)
    assert planner("帮我开筒灯") is None
    result = planner(text)
    assert result["结果"] == "unverified_plan" and result["计划"] is None
    assert len(calls) == 1
    assert result["云端调用"] is False and result["实物写入"] is False


def test_isolated_counted_entrypoint_and_wrong_mode(scope_kit, tmp_path):
    m, args, flags, heads = counted_fixture(scope_kit)
    model, _, _, _, dest = args
    report = m.build(*args, **flags, **heads)
    assert report["trial"] == "home.offline.counted.pair.v1"
    with pytest.raises(ValueError, match="kit_trial_mismatch"):
        m.verify(model, dest, report["digest"], **dict(flags, counted_pair=False))
    assert m.verify(model, dest, report["digest"], **flags) == report
    assert not (dest / "heads/answers.json").exists()
    src, out = tmp_path / "turns", tmp_path / "out"
    src.write_bytes(
        m.encoded(
            dict(
                room="展室",
                text="甲灯和乙灯开着吗",
                snapshot=dict(
                    devices=[dict(label=n, product_type=3, state={}) for n in ("甲灯", "乙灯", "丙灯")]
                ),
            )
        )
    )
    probe = """
import sys
sys.path[:0] = ["runtime/src", "runtime/scripts"]
import home_base_scope_trial as app
import home_base_counted_pair as pair
def load(*args):
    def score(rows):
        room=app.roles.from_snapshot("展室", {"devices":[dict(label=n,product_type=3,state={}) for n in ("甲灯","乙灯","丙灯")]})
        batch=pair.questions(room, "甲灯和乙灯开着吗")
        assert rows==[(q["state"],q["question"]) for q in batch]
        assert "共登记3盏灯" in rows[-1][1]["question"]
        return [[float(c==v) for c in q["codes"]] for q,v in zip(batch,("read","status","status","observe"),strict=True)],12
    return score
app.runtime=load
app.main()
"""
    cmd = [
        sys.executable,
        "-IB",
        "-c",
        probe,
        "--model",
        str(model),
        "--adapter",
        "adapter",
        "--receipt",
        "receipt.json",
        "--input",
        str(src),
        "--output",
        str(out),
        "--input-sha256",
        m.digest(src),
        "--heads",
        "heads",
        "--heads-sha256",
        report["heads_sha256"],
    ]
    rejected = subprocess.run(cmd, cwd=dest, capture_output=True)
    assert rejected.returncode != 0 and b"trial_mode_mismatch" in rejected.stderr and not out.exists()
    run = subprocess.run(cmd + ["--counted-pair"], cwd=dest, capture_output=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == dict(proposals=1, device_commands=0, sha256=m.digest(out))
    result = json.loads(out.read_bytes())
    assert result["trial"] == report["trial"] and not result["plan"]["executed"]
    assert result["plan"]["schema"] == "home.counted.pair.v1"
    assert result["plan"]["steps"] == [dict(device=n, operation="status") for n in ("甲灯", "乙灯")]
    (dest / "heads/first.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="kit_payload_mismatch"):
        m.verify(model, dest, report["digest"], **flags)


def test_standalone_scope_trial_uses_only_the_kit(scope_kit, tmp_path):
    m, args, flags, heads = scope_kit
    model, _, _, _, dest = args
    report = m.build(*args, **flags, **heads)
    assert report["format"] == m.SCOPE_KIT and report["trial"] == "home.offline.revision.v3"
    assert report["heads_sha256"] == heads["heads_sha256"]
    assert not (dest / "heads/answers.json").exists()
    assert set(json.loads((dest / "receipt.json").read_bytes())) == {"candidate", "inputs", "schema"}
    assert not (dest / "adapter/optimizer.pt").exists()
    with pytest.raises(ValueError, match="kit_schema"):
        m.verify(model, dest, report["digest"], lamp_groups=True, turn_review=True)
    src, out = tmp_path / "questions", tmp_path / "results"
    src.write_bytes(
        m.encoded(
            dict(
                room="展区",
                text="查询展灯是否开启",
                snapshot={"devices": [dict(label="展灯", product_type=3, state={})]},
            )
        )
    )
    probe = """
import sys
sys.path[:0] = ['runtime/src', 'runtime/scripts']
import home_base_scope_trial as app
def load(model, adapter, receipt):
    def score(rows):
        room = app.roles.from_snapshot('展区', {'devices':[dict(label='展灯',product_type=3,state={})]})
        queries = app.roles.turn.questions(room,'查询展灯是否开启')
        assert rows == [(q['state'],q['question']) for q in queries]
        return [[float(x == y) for x in q['codes']] for q,y in zip(queries,('read','status','observe'),strict=True)],18
    return score
app.runtime = load
app.main()
"""
    cmd = [
        sys.executable,
        "-IB",
        "-c",
        probe,
        "--model",
        str(model),
        "--adapter",
        "adapter",
        "--receipt",
        "receipt.json",
        "--input",
        str(src),
        "--output",
        str(out),
        "--input-sha256",
        m.digest(src),
        "--heads",
        "heads",
        "--heads-sha256",
        report["heads_sha256"],
    ]
    run = subprocess.run(cmd, cwd=dest, capture_output=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == dict(proposals=1, device_commands=0, sha256=m.digest(out))
    result = json.loads(out.read_bytes())
    assert result["plan"]["steps"] == [{"device": "展灯", "operation": "status"}]
    assert result["plan"]["executed"] is False and result["trial"] == report["trial"]
    assert m.verify(model, dest, report["digest"], **flags) == report
    (dest / "heads/revision.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="kit_payload_mismatch"):
        m.verify(model, dest, report["digest"], **flags)


@pytest.mark.parametrize(
    "fault", ["flags", "weights", "no_heads", "bad_hash", "extra_heads", "joint", "missing"]
)
def test_scope_package_rejects_mismatched_inputs_before_copy(scope_kit, fault):
    m, args, flags, heads = scope_kit
    _, _, receipt, manifest, dest = args
    if fault == "flags":
        flags["turn_review"] = False
    elif fault == "weights":
        path = heads["heads"] / "heads.json"
        path.write_bytes(m.encoded(json.loads(path.read_bytes()) | {"adapter": {}}))
        heads.update(heads_sha256=m.digest(path))
    elif fault == "no_heads":
        heads.clear()
    elif fault == "bad_hash":
        heads.update(heads_sha256="0" * 64)
    elif fault == "extra_heads":
        flags["scope_trial"] = False
    elif fault == "joint":
        manifest.write_bytes(m.encoded(json.loads(manifest.read_bytes()) | {"joint_supervision": False}))
        data = json.loads(receipt.read_bytes())
        data["inputs"]["manifest_sha256"] = m.digest(manifest)
        receipt.write_bytes(m.encoded(data))
    elif fault == "missing":
        (heads["heads"] / "omission.safetensors").unlink()
    with pytest.raises((ValueError, OSError)):
        m.build(*args, **flags, **heads)
    assert not dest.exists()


def test_referee_checks_kit_and_weight_before_loading_9b(scope_kit, monkeypatch, tmp_path):
    import home_base_channel_preview as preview
    import home_base_channel_referee as ref

    m, args, flags, heads = scope_kit
    model, *_, kit = args
    digest = m.build(*args, **flags, **heads)["digest"]
    folder = tmp_path / "judge"
    folder.mkdir()
    files = heads["heads"]
    binary = folder / "head.safetensors"
    binary.write_bytes((files / "scope.safetensors").read_bytes())
    meta = json.loads((files / "heads.json").read_bytes())["heads"]["scope"]
    spec = m.encoded(dict(version=ref.VERSION, kit=digest, **meta))
    (folder / "referee.json").write_bytes(spec)
    monkeypatch.setattr(preview.trial, "runtime", lambda *_: pytest.fail("unexpected runtime load"))
    pin = m.sha(spec)
    assert not ref.load(folder, pin, digest).training
    with pytest.raises(ValueError, match="incomplete_referee_binding"):
        preview.load(model, kit, digest, referee=folder)
    with pytest.raises(ValueError, match="referee_digest_mismatch"):
        preview.load(model, kit, digest, referee=folder, referee_sha256="2" * 64)
    with pytest.raises(ValueError, match="invalid_referee_manifest"):
        ref.load(folder, pin, "5" * 64)
    binary.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="checkpoint_mismatch"):
        preview.load(model, kit, digest, referee=folder, referee_sha256=pin)


def test_verified_channel_kit_cli(scope_kit, monkeypatch, tmp_path, capsys):
    import home_base_channel_preview as preview

    m, args, flags, heads = scope_kit
    model, *_, kit = args
    report = m.build(*args, **flags, **heads)
    row = dict(
        room="屋",
        text="查查廊灯的状态",
        registered_rooms=["屋"],
        snapshot=dict(devices=[dict(label="廊灯", product_type=3, state={})]),
    )
    frozen = tmp_path / "example.jsonl"
    output = tmp_path / "result.jsonl"
    frozen.write_bytes(m.encoded(row) + b"\n")
    calls = []

    def load(base, adapter, receipt):
        assert adapter == kit / "adapter" and base == model

        def score(rows):
            calls.append(rows)
            batch = preview.turn.questions(preview._input(row), row["text"])
            assert rows == [(q["state"], q["question"]) for q in batch]
            return [
                [float(c == v) for c in q["codes"]]
                for q, v in zip(batch, ("read", "status", "observe"), strict=True)
            ], 12

        return score

    monkeypatch.setattr(preview.trial, "runtime", load)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preview",
            "--model",
            str(model),
            "--kit",
            str(kit),
            "--digest",
            report["digest"],
            "--input",
            str(frozen),
            "--output",
            str(output),
            "--input-sha256",
            "0" * 64,
        ],
    )
    with pytest.raises(ValueError, match="wrong_preview_input"):
        preview.main()
    assert not output.exists() and not calls
    sys.argv[-1] = m.digest(frozen)
    preview.main()
    assert len(calls) == 1
    assert json.loads(capsys.readouterr().out) == dict(
        device_commands=0, proposals=1, sha256=m.digest(output)
    )
    result = json.loads(output.read_bytes())
    assert result["plan"]["steps"] == [{"device": "廊灯", "operation": "status"}]
    assert result["plan"]["executed"] is False and result["channel_consensus"] is False
    with pytest.raises(ValueError, match="new_private_output"):
        preview.main()
    (kit / "heads/scope.safetensors").write_bytes(b"altered")
    with pytest.raises(ValueError, match="kit_payload_mismatch"):
        preview.load(model, kit, report["digest"])
