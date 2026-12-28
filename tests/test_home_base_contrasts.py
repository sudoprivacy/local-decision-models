"""Matched runs use the real catalog and proposal adapter with synthetic scores."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as h
from ldm.home_base_yeelight import advise, from_snapshot


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contrasts as g

    records, proposals = [], []
    snap = {"devices": [{"product_type": 3, "label": n, "state": {}} for n in ("甲灯", "乙灯")]}
    room = from_snapshot("客厅", snap)
    for i, action in enumerate(("打开甲灯，乙灯别动", "关掉甲灯，乙灯别动")):
        op = ("on", "off")[i]
        for phase, prefix in [("plain", ""), ("now", "小李已经到了，现在"), ("future", "等小李到了再")]:
            text = prefix + action
            live = ["one", op, "preserve"]
            planned = ["mentor", "stop", "stop"]
            labels = planned if phase == "future" else live
            records.append(
                dict(
                    group=i,
                    phase=phase,
                    labels=labels,
                    input=dict(room="客厅", snapshot=deepcopy(snap), text=text),
                )
            )
            votes = live if i == 0 else labels
            probs = [
                [float(k == v) for k in row["codes"]]
                for row, v in zip(h.questions(room, text), votes, strict=True)
            ]
            proposals.append(advise(room, text, lambda _: (probs, 13)))
    return g, records, proposals


def test_replay_export_strips_answers_and_checks_whole_design(experiment, tmp_path):
    g, cases, _ = experiment
    dest = tmp_path / "unlabeled.jsonl"
    with pytest.raises(ValueError, match="incomplete_triplet"):
        g.export_inputs(cases[:-1], dest)
    assert not dest.exists()
    report = g.export_inputs(cases, dest)
    assert report == {"requests": 6, "input_sha256": g.sha(dest.read_bytes())}
    assert [json.loads(row) for row in dest.read_bytes().splitlines()] == [x["input"] for x in cases]
    with pytest.raises(FileExistsError):
        g.export_inputs(cases, dest)


@pytest.mark.parametrize("level", ["snapshot", "device", "state"])
def test_no_surplus_observation_data_in_export(experiment, tmp_path, level):
    g, cases, _ = experiment
    snap = cases[-1]["input"]["snapshot"]
    node = snap["devices"][0]
    {"snapshot": snap, "device": node, "state": node["state"]}[level]["extra"] = "private"
    dest = tmp_path / "input"
    with pytest.raises(ValueError, match="unexpected_"):
        g.export_inputs(cases, dest)
    assert not dest.exists()


def test_paired_execution_timing(experiment, tmp_path, monkeypatch, capsys):
    g, cases, proposals = experiment
    report = g.grade(cases, proposals)
    assert report["triplets"] == dict(n=2, complete=1)
    assert report["by_phase"]["future"] == dict(n=2, correct=1, write_errors=1)
    assert report["by_phase"]["now"]["correct"] == 2
    files = [tmp_path / v for v in ("answers", "proposals")]
    for path, records in zip(files, (cases, proposals), strict=True):
        path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in records), "utf8")
    argv = [
        "grade",
        "--cases",
        str(files[0]),
        "--proposals",
        str(files[1]),
        "--digest",
        g.sha(files[0].read_bytes()),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    g.main()
    assert json.loads(capsys.readouterr().out) == report
    argv[-1] = "0" * 64
    with pytest.raises(SystemExit):
        g.main()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "fault",
    [
        "drop",
        "extra",
        "reordered",
        "live",
        "illegal",
        "duplicate",
        "different_goal",
        "wrong_timing",
        "different_room",
        "different_tail",
        "corrupt",
    ],
)
def test_reject_invalid_contrasts(experiment, fault):
    g, cases, out = experiment
    if fault == "drop":
        cases.pop()
        out.pop()
    if fault == "extra":
        out.append(out[1])
    if fault == "reordered":
        out.reverse()
    if fault == "live":
        out[2]["executed"] = True
    if fault == "illegal":
        out[0]["steps"][0]["operation"] = "run"
    if fault == "duplicate":
        cases.extend(cases[:1])
        out.extend(out[:1])
    if fault == "different_goal":
        cases[1]["labels"][1] = "off"
    if fault == "wrong_timing":
        cases[2]["labels"] = cases[0]["labels"]
    if fault == "different_room":
        cases[0]["input"]["registered_rooms"] = ["客厅", "餐厅"]
    if fault == "different_tail":
        r = cases[2]["input"]
        r["text"] = "等小李到了再打开乙灯，甲灯别动"
        room = from_snapshot(r["room"], r["snapshot"])
        out[2] = advise(
            room, r["text"], lambda rows: ([[0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1]], 7)
        )
    if fault == "corrupt":
        out[3]["preserve"] = []
    with pytest.raises(ValueError):
        g.grade(cases, out)
