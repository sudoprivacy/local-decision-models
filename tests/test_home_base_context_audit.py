"""Matched independent commands, background, omitted devices and no-action uses."""

import json
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_context_audit as audit
    import home_base_prepare as prep
    import home_base_score as scorer
    from test_home_base_scope_trial import bundle

    folder = tmp_path / "input"
    source = dict(
        rooms=[
            dict(name="书斋", devices=[dict(name=n, kind="lamp") for n in ("壁灯", "排灯")]),
            dict(name="过道", devices=[dict(name="柱灯", kind="lamp")]),
        ],
        train=[dict(room="过道", text="点亮柱灯", labels=["one", "on"])],
        held=[
            dict(room="书斋", text=text, labels=y.split())
            for text, y in [
                ("打开壁灯，排灯保持", "one on preserve"),
                ("我修好了吊扇，打开壁灯，排灯保持", "one on preserve"),
                ("开启吊扇，打开壁灯，排灯保持", "stop stop stop"),
                ("午饭后打开壁灯，排灯保持", "mentor stop stop"),
            ]
        ],
    )
    opts = dict(lamp_groups=True, turn_review=True)
    key = prep.write_bundle(source, folder, 13, **opts)["digest"]
    spec = dict(bundle=key, groups=[[0, 1, 2, 3]])
    batches = json.loads((folder / "held.private.json").read_bytes())

    def vote(i, *answer):
        matrix = [[float(c == a) for c in q["codes"]] for a, q in zip(answer, batches[i], strict=True)]
        return scorer.score_batch(batches[i], lambda _: (matrix, 7), turn_review=True)

    correct = [
        vote(i, *row["labels"], audit.audit.turn.category(row["labels"][0]))
        for i, row in enumerate(source["held"])
    ]
    directory = tmp_path / "heads"
    directory.mkdir()
    m = audit.audit.trial
    heads = m.load_heads(directory, *bundle(m, directory))

    class Empty:
        def predict(self, rows):
            return [() for _ in rows]

    heads["omission"] = Empty()

    def compare(left, right):
        return audit.compare(folder, spec, (left, heads), (right, heads))

    return compare, correct, vote, spec, audit, source, prep


def test_isolated_review_cannot_pass_a_worse_model(sample):
    compare, good, vote, *_ = sample
    ref, new = good.copy(), good.copy()
    ref[1] = vote(1, "one", "on", "preserve", "hold")
    new[0] = vote(0, "pair", "on", "on", "named_now")
    saved = deepcopy((ref, new))
    result = compare(ref, new)
    assert (ref, new) == saved
    assert result["complete"]["reference"]["all_four"] == 0
    assert result["complete"]["review_swap_only"]["all_four"] == 1
    assert result["diagnostic_review_swap_only"]["all"]["candidate_correct"] == 4
    assert result["complete"]["candidate"] == {"all_four": 0, "background_and_extra": 1}
    assert result["effects"]["reference"]["review_lost_correct_write"] == 1
    final = result["stages"]["final"]["all"]
    assert final["candidate_correct"] == final["reference_correct"] == 3
    assert final["candidate_changed_preserved"] == final["new_write_errors"] == 1
    assert "lost_correct_writes" in result["offline_holds"]
    assert "incomplete_context_groups" in result["offline_holds"]
    assert "壁灯" not in json.dumps(result, ensure_ascii=False)
    assert result["device_commands"] == 0


def test_rejection_and_required_mentor_are_different(sample):
    compare, good, vote, *_ = sample
    rows = good.copy()
    rows[2] = vote(2, "one", "on", "preserve", "hold")
    rows[3] = vote(3, "one", "on", "preserve", "hold")
    report = compare(good, rows)
    assert report["effects"]["candidate"]["review_removed_write_error"] == 2
    assert report["stages"]["review"]["nonexecuting"]["candidate_correct"] == 0
    assert "regressed" in report["offline_holds"]
    assert compare(rows, good)["offline_holds"] == ["separate_regression_required"]


@pytest.mark.parametrize("damage", ["digest", "vote", "short", "swapped", "repeat", "bool"])
def test_only_bound_complete_scores_and_cases(sample, damage):
    compare, rows, _, spec, *_ = sample
    damaged = deepcopy(rows)
    if damage == "digest":
        damaged[1]["h"] = "0" * 64
    if damage == "vote":
        damaged[0]["votes"][0][0] = "stop"
    if damage == "short":
        damaged.pop()
    if damage == "swapped":
        damaged.reverse()
    if damage == "repeat":
        spec["groups"][0][1] = 2
    if damage == "bool":
        spec["groups"][0][0] = False
    with pytest.raises(ValueError):
        compare(rows, damaged)


@pytest.mark.parametrize("change", ["goal", "ordered_names", "extra", "control", "metric"])
def test_context_group_must_keep_target_and_change_purpose(sample, tmp_path, change):
    _, _, _, spec, audit, source, prep = sample
    _, context, extra, control = source["held"]
    if change == "goal":
        context["labels"][1] = "off"
    if change == "ordered_names":
        extra["text"] = "排灯保持，打开壁灯和吊扇"
    if change == "extra":
        extra["labels"][0] = "mentor"
    if change == "control":
        control["labels"] = ["one", "on", "preserve"]
    if change == "metric":
        control["metric"] = "no_write"
    folder = tmp_path / "changed"
    spec["bundle"] = prep.write_bundle(source, folder, 1, lamp_groups=True, turn_review=True)["digest"]
    with pytest.raises(ValueError):
        audit._cases(folder, spec)
