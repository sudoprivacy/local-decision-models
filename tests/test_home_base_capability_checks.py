from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def cap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_capability_checks

    return home_base_capability_checks


@pytest.fixture
def doc():
    nodes = [
        dict(label="灯甲", display_name="吊灯", product_type=3, state={}),
        dict(label="灯乙", product_type=3, state={}),
        dict(label="帘子", product_type=6, state={}),
        dict(label="设备一", product_type=13, state=dict(channel_power={"1": None})),
        dict(label="模块二", product_type=7, state=dict(channel_power={"1": None, "2": None})),
        dict(label="探头", product_type=138, state={}),
    ]
    return dict(
        room="教室", registered_rooms=["教室"], registered_scenes=["午休"], snapshot=dict(devices=nodes)
    )


def test_checks_span_catalog_and_ignore_input_order(cap, doc):
    original = deepcopy(doc)
    labels = cap.generate(doc)
    assert doc == original
    doc["snapshot"]["devices"].reverse()
    assert cap.generate(doc) == labels
    assert len(labels) == len({case["text"] for case in labels}) == 34
    assert not any("灯甲" in case["text"] for case in labels)
    assert {tuple(step) for t in labels for step in t["steps"] if step[0] == "探头"} == {
        ("探头", "lux"),
        ("探头", "motion"),
        ("探头", "status"),
    }
    for name, channels in [("设备一", [1]), ("模块二", [1, 2])]:
        found = [s[1:] for t in labels for s in t["steps"] if s[0] == name]
        assert sorted(found) == sorted(
            [["status"], ["backlight_on"], ["backlight_off"]]
            + [[op, i] for i in channels for op in ("close", "open")]
        )
    assert [t["steps"] for t in labels if t["family"] == "all_on"] == [[["吊灯", "on"], ["灯乙", "on"]]]


def test_no_lamp_group_without_lamps(cap, doc):
    doc["snapshot"]["devices"] = doc["snapshot"]["devices"][-1:]
    doc.pop("registered_scenes")
    assert sorted(t["route"] for t in cap.generate(doc)) == ["inventory", "read", "read", "read"]


def test_label_collision_refuses_ambiguous_tests(cap, doc):
    doc["snapshot"]["devices"][1]["label"] = "亮度"
    with pytest.raises(ValueError, match="ambiguous_probe"):
        cap.generate(doc)


def fixture_rows(cap, doc, labels, *, wrong=False):
    svc = cap.matrix.service
    rows = []
    for label in labels:
        req = svc.packet("a" * 64, cap.sha(cap.encoded(doc)), label["text"], **cap.matrix._FLAGS)
        steps = []
        for name, op, *number in label["steps"]:
            step = dict(device=name, operation=op)
            if number:
                step["channel" if op in ("open", "close") else "value"] = number[0]
            steps.append(step)
        if wrong and label["family"] == "all_on":
            steps.pop()
        if wrong and label["family"] == "lamp_brightness":
            steps[0]["value"] += 1
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            executed=False,
            inference_ms=3,
            request_binding="d" * 64,
            route=label["route"],
            steps=steps,
            preserve=[],
        )
        answer = dict(
            schema=req["schema"],
            scheduled=False,
            cloud=False,
            plan=plan,
            planner_ms=5,
            batches=1,
            scope_batches=0,
            binding=svc.wire.digest([req, plan, 5, 1, 0]),
        )
        rows.append([req, answer])
    return rows


def test_full_binding_and_no_private_report_fields(cap, doc):
    labels = cap.generate(doc)
    rows = fixture_rows(cap, doc, labels)
    result = cap.audit(doc, labels, rows, kit="a" * 64)
    assert result["total"] == dict(total=34, exact=34, bad_write=0)
    assert "吊灯" not in str(result)
    result = cap.audit(doc, labels, fixture_rows(cap, doc, labels, wrong=True), kit="a" * 64)
    assert result["total"] == dict(total=34, exact=31, bad_write=3, partial_write=1, wrong_write=2)


@pytest.mark.parametrize(
    "fault", ["missing", "extra", "changed", "kit", "replay", "response", "executed", "catalog"]
)
def test_evidence_must_match_the_entire_set(cap, doc, fault):
    labels = cap.generate(doc)
    rows = fixture_rows(cap, doc, labels)
    kit = "a" * 64
    if fault == "missing":
        rows.pop()
    elif fault == "extra":
        rows.append(rows[0])
    elif fault == "changed":
        labels[1]["steps"].clear()
    elif fault == "kit":
        kit = "b" * 64
    elif fault == "replay":
        rows[1][0]["id"] = rows[0][0]["id"]
    elif fault == "response":
        rows[1][1] = rows[0][1]
    elif fault == "executed":
        rows[1][1]["plan"]["executed"] = True
    else:
        doc["registered_rooms"].append("走道")
    with pytest.raises(ValueError):
        cap.audit(doc, labels, rows, kit=kit)
