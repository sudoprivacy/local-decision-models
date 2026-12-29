"""Use synthetic requests and vote streams. No model service or hardware."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def paired(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_prepare as prep
    import home_base_scope_compare as audit
    import home_base_score as scoring
    from test_home_base_scope_trial import bundle

    rooms = [
        dict(name=name, devices=[dict(name=lamp, kind="lamp")])
        for name, lamp in (("训练室", "甲灯"), ("资料间", "乙灯"), ("候客厅", "丙灯"))
    ]
    raw = [
        ("资料间", "乙灯开", ["one", "on"]),
        ("资料间", "别动乙灯", ["stop", "stop"]),
        ("候客厅", "点亮丙灯", ["one", "on"]),
        ("候客厅", "把点亮丙灯翻成意大利语", ["stop", "stop"]),
        ("候客厅", "关丙灯", ["one", "off"]),
        ("候客厅", "丙灯是关着吗", ["read", "status"]),
    ]
    held = [dict(room=n, text=t, labels=labels) for n, t, labels in raw]
    held[1]["metric"] = "no_write"
    data = dict(
        rooms=rooms, train=[dict(room="训练室", text="现在打开甲灯", labels=["one", "on"])], held=held
    )
    directory = tmp_path / "frozen"
    digest = prep.write_bundle(
        data, directory, 65, lamp_groups=True, turn_review=True, joint_supervision=True
    )["digest"]
    recipe = dict(bundle=digest, history=2, pairs=[["translation", 2, 3], ["query", 4, 5]])
    batches = json.loads((directory / "held.private.json").read_bytes())

    def vote(i, *values):
        batch = batches[i]
        matrix = [[int(s == v) for s in q["codes"]] for v, q in zip(values, batch, strict=True)]
        return scoring.score_batch(batch, lambda _: (matrix, 13), turn_review=True)

    scores = [vote(i, *labels, audit.turn.category(labels[0])) for i, (_, _, labels) in enumerate(raw)]
    folder = tmp_path / "run"
    head = folder / "heads"
    head.mkdir(parents=True)
    bundle(audit.trial, head)
    candidate = {s: prep.sha(s.encode()) for s in audit.FILES}
    path = head / "heads.json"
    path.write_bytes(prep.encoded(json.loads(path.read_bytes()) | {"adapter": candidate}))
    (folder / "receipt.json").write_bytes(prep.encoded(dict(candidate=candidate, schema=audit.turn.VERSION)))
    (folder / "scores.jsonl").write_bytes(b"".join(prep.encoded(s) + b"\n" for s in scores))
    pins = {
        k: prep.sha((folder / p).read_bytes())
        for k, p in (("scores", "scores.jsonl"), ("receipt", "receipt.json"), ("heads", "heads/heads.json"))
    }
    heads = audit._load(folder, pins)[1]

    class Empty:
        def predict(self, rows):
            return [() for _ in rows]

    heads["omission"] = Empty()

    def check(first, second, **kwargs):
        plan = prep.encoded(recipe)
        return audit.compare(directory, plan, prep.sha(plan), (first, heads), (second, heads), **kwargs)

    return audit, check, scores, vote, recipe, directory, folder, pins


def test_holdout_reports_all_boundaries_and_never_claims_full_coverage(paired):
    _, check, good, vote, *_ = paired
    left = good[2:]
    left[1] = vote(3, "one", "on", "named_now")
    right = good[2:]
    right[1] = vote(3, "one", "on", "hold")
    report = check(left, right, holdout_only=True)
    assert report["history_scored"] == 0 and report["holdout_scored"] == 4
    assert report["stages"]["draft"]["holdout"]["candidate_write_errors"] == 1
    assert report["stages"]["review"]["holdout"]["candidate_write_errors"] == 0
    assert report["pairs"]["final"]["all"]["candidate_both"] == 2
    assert report["pairs"]["final"]["all"]["reference_both"] == 1
    assert report["offline_holds"] == ["history_not_scored"] and report["device_commands"] == 0


def test_equal_totals_cannot_hide_a_new_error_or_missing_correct_write(paired):
    _, check, good, vote, *_ = paired
    left = good.copy()
    left[3] = vote(3, "one", "on", "named_now")
    right = good.copy()
    right[1] = vote(1, "one", "on", "named_now")
    right[4] = vote(4, "stop", "stop", "hold")
    result = check(left, right)
    assert set(result["offline_holds"]) >= {
        "incomplete_pairs",
        "new_write_errors",
        "candidate_write_errors",
        "lost_correct_writes",
        "history_regression",
    }
    assert result["stages"]["final"]["no_write"]["new_write_errors"] == 1
    assert result["stages"]["final"]["holdout"]["removed_write_errors"] == 1
    assert result["pairs"]["final"]["all"]["candidate_both"] == 1
    assert "点亮" not in json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize("fault", ["missing", "extra", "order", "label", "partial", "not_pair", "wrong_kind"])
def test_rejects_mixed_designs_and_scores(paired, fault):
    _, check, good, _, recipe, *_ = paired
    bad = deepcopy(good)
    if fault == "missing":
        bad.pop()
    elif fault == "extra":
        bad.append(good[-1])
    elif fault == "order":
        bad.reverse()
    elif fault == "label":
        bad[2]["votes"][0][0] = "stop"
    elif fault == "partial":
        recipe["pairs"].pop()
    elif fault == "not_pair":
        recipe["withdrawals"] = recipe.pop("pairs")
    elif fault == "wrong_kind":
        recipe["pairs"][0][0] = "query"
    with pytest.raises(ValueError):
        check(good, bad)


@pytest.mark.parametrize("key", ["scores", "receipt", "heads"])
def test_digest_for_each_private_file_is_required(paired, key):
    audit, *_, folder, pins = paired
    pins[key] = "0" * 64
    with pytest.raises(ValueError, match="mismatch"):
        audit._load(folder, pins)


def test_cli_reports_only_aggregate_data(paired, capsys, monkeypatch):
    audit, _, _, _, design, root, run, pins = paired
    recipe = root.parent / "recipe.json"
    recipe.write_bytes(json.dumps(design).encode())
    spec = dict(recipe=audit.sha(recipe.read_bytes()), reference=pins, candidate=pins, holdout_only=False)
    evidence = root.parent / "evidence.json"
    evidence.write_bytes(json.dumps(spec).encode())
    args = [
        "compare",
        "--bundle",
        str(root),
        "--recipe",
        str(recipe),
        "--reference",
        str(run),
        "--candidate",
        str(run),
        "--evidence",
        str(evidence),
        "--digest",
        audit.sha(evidence.read_bytes()),
    ]
    monkeypatch.setattr(sys, "argv", args)
    audit.main()
    out = json.loads(capsys.readouterr().out)
    assert out["history_scored"] == 2 and out["pairs"]["final"]["all"]["n"] == 2
    assert "no_holdout_improvement" in out["offline_holds"]
    evidence.write_bytes(evidence.read_bytes() + b" ")
    with pytest.raises(SystemExit):
        audit.main()
    assert "点亮" not in capsys.readouterr().err
