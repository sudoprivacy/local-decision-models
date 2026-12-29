"""Synthetic, offline four-way preservation checks."""

import json
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_prepare as prep
    import home_base_quartets as app
    import home_base_score as scorer
    from test_home_base_scope_trial import bundle

    m = app.audit.trial
    lamps = [dict(name=x, kind="lamp") for x in ("东边灯", "西边灯")]
    records = [
        ("保留东边灯，关西边灯", ["one", "preserve", "off"]),
        ("开东边灯，保留西边灯", ["one", "on", "preserve"]),
        ("开东边灯，关西边灯", ["pair", "on", "off"]),
        ("东边灯和西边灯都别调", ["stop", "stop", "stop"]),
        ("半小时后开东边灯", ["mentor", "stop"]),
    ]
    folder = tmp_path / "bundle"
    sample = dict(
        rooms=[
            dict(name="样板房", devices=lamps),
            dict(name="训练间", devices=[dict(name="环灯", kind="lamp")]),
        ],
        train=[dict(room="训练间", text="开环灯", labels=["one", "on"])],
        held=[dict(room="样板房", text=t, labels=y) for t, y in records],
    )
    files = prep.write_bundle(sample, folder, 99, lamp_groups=True, turn_review=True, joint_supervision=True)
    spec = dict(bundle=files["digest"], quartets=[[0, 1, 2, 3]], controls=[4])
    batches = json.loads((folder / "held.private.json").read_bytes())

    def vote(idx, *choices):
        batch = batches[idx]
        matrix = [[float(code == c) for code in q["codes"]] for q, c in zip(batch, choices, strict=True)]
        return scorer.score_batch(batch, lambda _: (matrix, 4), turn_review=True)

    raw = [vote(i, *y, app.audit.turn.category(y[0])) for i, (_, y) in enumerate(records)]
    directory = tmp_path / "heads"
    directory.mkdir()
    digest, adapter = bundle(m, directory)
    heads = m.load_heads(directory, digest, adapter)

    class Empty:
        def predict(self, rows):
            return [() for _ in rows]

    heads["omission"] = Empty()

    def report(a, b):
        return app.compare(folder, spec, (a, heads), (b, heads))

    return app, report, spec, raw, vote, folder, sample


def test_disjoint_groups_full_results_and_independent_control(inputs):
    _, report, _, good, vote, *_ = inputs
    partial = good.copy()
    partial[1] = vote(1, "pair", "on", "on", "named_now")
    partial[4] = vote(4, "one", "on", "named_now")
    result = report(good, partial)
    for stage in ("draft", "review", "final"):
        assert result["groups"][stage]["all_four"] == {"reference": 1, "candidate": 0}
        totals = result["stages"][stage]
        assert totals["controls"]["candidate_write_errors"] == 1
        assert totals["grouped"]["candidate_changed_preserved"] == 1
        assert totals["grouped"]["lost_correct_writes"] == 1
    assert result["votes"]["candidate"]["only_first"]["review_correct"] == 1
    assert "incomplete_controls" in result["offline_holds"]
    assert "incomplete_quartets" in result["offline_holds"]
    assert result["device_commands"] == 0
    assert "东边灯" not in json.dumps(result, ensure_ascii=False)


def test_distinguish_route_conflict_and_last_review(inputs):
    _, report, _, good, vote, *_ = inputs
    other = good.copy()
    other[0] = vote(0, "pair", "preserve", "off", "named_now")
    other[1] = vote(1, "one", "on", "preserve", "hold")
    result = report(other, good)
    assert result["votes"]["reference"]["only_second"]["objects_right_route_wrong"] == 1
    assert result["votes"]["reference"]["only_first"]["review_correct"] == 0
    assert result["stages"]["draft"]["grouped"]["reference_correct"] == 3
    assert result["stages"]["review"]["grouped"]["reference_correct"] == 2
    assert result["groups"]["final"]["all_four"]["candidate"] == 1
    assert result["offline_holds"] == ["separate_regression_required"]


@pytest.mark.parametrize(
    "ids,controls",
    [
        ([0, 1, 2, 3], []),
        ([0, 1, 2, 3], [3]),
        ([1, 0, 2, 3], [4]),
        ([False, 1, 2, 3], [4]),
        ([0, 1, 2, 3, 4], []),
        ([0, 1, 2, 5], [4]),
        ([0, 1, 2, 4], [3]),
    ],
)
def test_reject_bad_partition_or_unrelated_fourth_item(inputs, ids, controls):
    _, report, spec, good, *_ = inputs
    spec.update(quartets=[ids], controls=controls)
    with pytest.raises(ValueError):
        report(good, good)


def test_wrong_target_order_action_or_metric(inputs, tmp_path):
    app, _, spec, _, _, _, data = inputs
    import home_base_prepare as prep

    for i, replacement in enumerate(
        [
            {"text": "西边灯关了，东边灯打开", "labels": ["pair", "off", "on"]},
            {"labels": ["pair", "on", "on"]},
            {"labels": ["stop", "stop", "stop"], "metric": "no_write"},
        ]
    ):
        d = deepcopy(data)
        d["held"][2].update(replacement)
        path = tmp_path / f"set-{i}"
        spec["bundle"] = prep.write_bundle(
            d, path, 99, lamp_groups=True, turn_review=True, joint_supervision=True
        )["digest"]
        with pytest.raises(ValueError):
            app._cases(path, spec)


def test_no_truncated_or_reordered_results(inputs):
    _, report, _, good, *_ = inputs
    with pytest.raises(ValueError):
        report(good, good[:-1])
    with pytest.raises(ValueError, match="response_mismatch"):
        report(good, good[::-1])
