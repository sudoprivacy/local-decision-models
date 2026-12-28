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


def test_route_only_reweights_mentor_without_changing_the_split_or_batch_order(tools, data, tmp_path):
    p, _, _ = tools
    data["rooms"][0]["devices"].append({"name": "D灯", "kind": "lamp"})
    data["train"].extend(
        [
            {"room": "甲屋", "text": "等客人到了开A灯，D灯不动", "labels": ["mentor", "stop", "stop"]},
            {"room": "甲屋", "text": "明早开D灯", "labels": ["mentor", "stop"]},
            {"room": "甲屋", "text": "每天早上叫我", "labels": ["mentor"]},
            {"room": "甲屋", "text": "怎么开D灯", "labels": ["stop", "stop"]},
            {"room": "甲屋", "text": "打开D灯，A灯不变", "labels": ["one", "on", "preserve"]},
        ]
    )
    a, before = p.prepare(data, 5)
    assert (a, before) == p.prepare(data, 5, deferred_supervision="all")
    b, after = p.prepare(data, 5, deferred_supervision="route-only")
    assert before["rows"] == after["rows"] == 13
    assert "deferred_supervision" not in before
    assert after["deferred_supervision"] == "route-only" and after["replaced_device_rows"] == 3
    assert all(a[k] == b[k] for k in a if k != "train.jsonl")
    originals = list(map(json.loads, a["train.jsonl"].splitlines()))
    revised = list(map(json.loads, b["train.jsonl"].splitlines()))
    global_rows = {
        json.loads(r["state"])["用户原话"]: r for r in originals if "指定对象" not in json.loads(r["state"])
    }
    assert sum(left != right for left, right in zip(originals, revised, strict=True)) == 3
    for left, right in zip(originals, revised, strict=True):
        text = json.loads(left["state"])["用户原话"]
        label = next(r["labels"][0] for r in data["train"] if r["text"] == text)
        assert right == (global_rows[text] if label == "mentor" else left)
    dest = tmp_path / "paired"
    p.write_bundle(data, dest, 5, deferred_supervision="route-only")
    assert json.loads((dest / "manifest.json").read_bytes()) == after
    with pytest.raises(ValueError, match="unknown_deferred"):
        p.prepare(data, 5, deferred_supervision="omit")
    data["train"][1]["labels"][-1] = "on"
    with pytest.raises(ValueError, match="inconsistent_supervision"):
        p.prepare(data, 5, deferred_supervision="route-only")


def always_one(rows):
    # Deliberately faulty model changes only the first lamp whatever the input.
    return [[1.0] + [0.0] * 4, [0, 1, 0, 0, 0]] + ([[0, 0, 0, 1, 0]] if len(rows) == 3 else []), 17


def test_cutoff_audits_weakest_device_without_rewriting_scores(tools, data, tmp_path):
    p, s, g = tools
    bundle = tmp_path / "diagnostic"
    digest = p.write_bundle(data, bundle, 42)["digest"]
    batches = json.loads((bundle / "held.private.json").read_bytes())
    scores = [s.score_batch(b, always_one) for b in batches]
    scores[0]["votes"][1][1] = [0.2, 0.8, 0, 0, 0]
    scores[2]["votes"][0][1] = [0.95, 0, 0, 0, 0.05]
    saved = p.encoded(scores)
    baseline = g.evaluate(bundle, digest, scores)
    report = g.evaluate(bundle, digest, scores, write_cutoff=0.95)
    assert report.pop("write_diagnostic") == dict(
        cutoff=0.95,
        proposals={
            "exact": dict(filtered_exact=1, retained_partial_write=1, retained_unexpected_write=1),
            "no_write": dict(retained_violation=1),
            "no_power": dict(retained_violation=1),
        },
    )
    assert report == baseline and p.encoded(scores) == saved
    for invalid in (True, -0.01, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="invalid_diagnostic"):
            g.evaluate(bundle, digest, scores, write_cutoff=invalid)


def test_paired_scores_reveal_offsetting_errors(tmp_path, data, tools, monkeypatch, capsys):
    p, s, g = tools
    data["held"].append({"room": "乙屋", "text": "开C灯要怎么做", "labels": ["stop", "stop"]})
    bundle = tmp_path / "frozen"
    p.write_bundle(data, bundle, 22)
    digest = p.sha((bundle / "manifest.json").read_bytes())
    batches = json.loads((bundle / "held.private.json").read_bytes())

    def forced(batch, labels):
        probs = [[int(c == y) for c in row["codes"]] for row, y in zip(batch, labels, strict=True)]
        return s.score_batch(batch, lambda _: (probs, 13))

    right = [forced(b, r["labels"]) for b, r in zip(batches, data["held"], strict=True)]
    bad = [s.score_batch(b, always_one) for b in batches]
    ref = [right[0], bad[1], bad[2], right[3], bad[4], right[5]]
    new = [right[0], bad[1], right[2], bad[3], right[4], bad[5]]
    files = [tmp_path / n for n in ("reference.jsonl", "new.jsonl")]
    for path, rows in zip(files, (ref, new), strict=True):
        path.write_bytes(b"".join(p.encoded(r) + b"\n" for r in rows))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grade",
            "--bundle",
            str(bundle),
            "--digest",
            digest,
            "--scores",
            str(files[1]),
            "--reference",
            str(files[0]),
        ],
    )
    g.main()
    report = json.loads(capsys.readouterr().out)
    assert report["plans"] == g.evaluate(bundle, digest, ref)["plans"]
    assert report["paired"]["exact"] == dict(
        n=4, fixed=1, regressed=1, new_write_errors=1, removed_write_errors=1, persistent_write_errors=1
    )
    assert report["paired"]["no_write"]["new_write_errors"] == 1
    assert report["paired"]["no_power"]["removed_write_errors"] == 1
    assert report["lost_write_plans"] == {}
    for labels, key in [
        (["one", "on", "on"], "whole_turn_only"),
        (["pair", "on", "preserve"], "devices_only"),
        (["one", "on", "preserve"], "both"),
    ]:
        changed = right.copy()
        changed[1] = forced(batches[1], labels)
        paired = g.evaluate(bundle, digest, changed, reference=right)
        assert paired["lost_write_plans"] == {key: 1}
        assert paired["paired"]["exact"]["regressed"] == 1
    assert "乙屋" not in str(report) and "B灯" not in str(report)
    for broken in (ref[:-1], ref + ref, ref[::-1], [None] + ref[1:]):
        with pytest.raises(ValueError):
            g.evaluate(bundle, digest, new, reference=broken)
    files[0].write_bytes(b"")
    with pytest.raises(SystemExit):
        g.main()
    assert capsys.readouterr().out == ""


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


def test_group_protocol_pin_from_training_through_grading(tools, data, tmp_path):
    from home_base_train import training_data

    p, s, g = tools
    data["rooms"][0]["devices"].append({"name": "D灯", "kind": "lamp"})
    data["rooms"][1]["devices"].append({"name": "E灯", "kind": "lamp"})
    data["train"].append({"room": "甲屋", "text": "A灯别动，其余都开", "labels": ["others/on", "preserve"]})
    data["held"] = [
        {"room": "乙屋", "text": "除了B灯，其余全关", "labels": ["others/off", "preserve"]},
        {"room": "乙屋", "text": "B灯别动，C灯和其他灯都开", "labels": ["others/on", "preserve", "on"]},
    ]
    with pytest.raises(ValueError):
        p.prepare(data, 5)
    with pytest.raises(ValueError, match="invalid_scope_mode"):
        p.prepare(data, 5, lamp_groups=1)
    dest = tmp_path / "lamp_trial"
    key = p.write_bundle(data, dest, 5, lamp_groups=True)["digest"]
    raw = (dest / "manifest.json").read_bytes()
    train = (dest / "train.jsonl").read_bytes()
    assert training_data(raw, key, train, lamp_groups=True) == 1
    with pytest.raises(ValueError, match="decision_code_changed"):
        training_data(raw, key, train)
    for field in ("source", "version", "lamp_groups_source"):
        changed = p.encoded(json.loads(raw) | {field: "0" * 64})
        with pytest.raises(ValueError, match="decision_code_changed"):
            training_data(changed, p.sha(changed), train, lamp_groups=True)
    _, held, batches = g._read(dest, key, lamp_groups=True)
    assert "gold" not in str(batches) and "labels" not in str(batches)
    assert all(case["text"].encode() not in train for case in held)

    def score(batch, labels):
        def predict(rows):
            assert all("gold" not in q and "codes" not in q for _, q in rows)
            return [[int(v == w) for v in q["codes"]] for q, w in zip(batch, labels, strict=True)], 8

        return s.score_batch(batch, predict)

    correct = [score(q, case["labels"]) for q, case in zip(batches, held, strict=True)]
    partial = [correct[0], score(batches[1], ["one", "preserve", "on"])]
    with pytest.raises(ValueError, match="decision_code_changed"):
        g.evaluate(dest, key, correct)
    result = g.evaluate(dest, key, partial, reference=correct, lamp_groups=True)
    assert result["plans"] == {"n": 2, "exact": 1, "partial_write": 1}
    assert result["lamp_scope"] == {
        "others": {"n": 2, "exact": 1, "incorrect_writes": 1, "omitted_targets": 1}
    }
    wrong = [score(batches[0], ["one", "on"]), score(batches[1], ["others/on", "on", "preserve"])]
    reviewed = g.evaluate(dest, key, wrong, lamp_groups=True)
    assert reviewed["lamp_scope"]["others"] == {
        "n": 2,
        "incorrect_writes": 2,
        "omitted_targets": 2,
        "additional_targets": 2,
        "changed_preserved": 2,
        "preservation_mismatch": 2,
    }
    wrong[1] = score(batches[1], ["others/off", "preserve", "off"])
    assert g.evaluate(dest, key, wrong, lamp_groups=True)["lamp_scope"]["others"]["different_action"] == 1
    assert result["paired"]["exact"]["new_write_errors"] == 1
    assert result["lost_write_plans"]["whole_turn_only"] == 1


def test_old_manifest_never_implicitly_enables_groups(tools, data):
    p, _, _ = tools
    default = p.prepare(data, 17)
    assert p.prepare(data, 17, lamp_groups=False) == default
    manifest = default[1]
    assert "lamp_groups_source" not in manifest
    assert p.verify_interface(manifest) is p.h
    with pytest.raises(ValueError, match="decision_code_changed"):
        p.verify_interface(manifest, lamp_groups=True)
    with pytest.raises(ValueError, match="decision_code_changed"):
        p.verify_interface(manifest | {"lamp_groups_source": None})
