"""Only artificial, offline plans and rooms."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ldm.home_base_yeelight import _step


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_release_audit

    return home_base_release_audit


def trio(m):
    c = m.coverage
    labels = []
    before = []
    after = []
    for effect, suffix in zip(("keep", "on", "off"), ("不动", "也打开", "关掉"), strict=True):
        text = "打开青灯，灰灯" + suffix
        data = dict(
            room="小屋",
            registered_rooms=["小屋"],
            text=text,
            snapshot=dict(devices=[dict(product_type=3, label=name, state={}) for name in ("青灯", "灰灯")]),
        )
        steps = [["青灯", "on"]]
        if effect != "keep":
            steps.append(["灰灯", effect])
        keep = ["灰灯"] if effect == "keep" else []
        goal = dict(route="write", steps=steps, preserve=keep)
        labels.append(dict(record=data, expected=goal, metric="intent", split="new_rooms", contrast=0))
        result = dict(
            trial=c.PREVIEW_VERSION,
            record=c.sha(c.encoded(data)),
            explicit_preserve=keep,
            withdrawn=[],
            plan=dict(
                mode="advice",
                executed=False,
                schema=c.turn.VERSION,
                request_binding=c.turn.binding(c._input(data), text),
                route="write",
                steps=[_step(*s) for s in steps],
                preserve=keep,
                inference_ms=10,
            ),
        )
        after.append(result)
        earlier = deepcopy(result)
        earlier.update(explicit_preserve=["灰灯"])
        earlier["plan"].update(steps=[_step("青灯", "on")], preserve=["灰灯"])
        before.append(earlier)
    return labels, before, after


def test_full_plan_and_triple(m):
    inputs = trio(m)
    report = m.audit(*[lst + lst for lst in inputs])
    assert report["unique"] == report["repeated"] == 3
    assert report["contrasts"] == dict(
        groups=1,
        before_complete=0,
        after_complete=1,
        before_changed_protected=0,
        after_changed_protected=0,
        before_mistook_fixed_for_keep=2,
        after_mistook_fixed_for_keep=0,
    )
    assert report["operations"]["lamp/on"]["paired"]["fixed"] == 2
    assert report["operations"]["lamp/off"]["paired"]["fixed"] == 1
    assert len(report["missing"]) == 23
    for private in ("小屋", "青灯", "灰灯", inputs[2][1]["record"]):
        assert private not in json.dumps(report, ensure_ascii=False)


def test_constraints_are_separate_and_do_not_inflate_local_success(m):
    labels, old, new = trio(m)
    for label in labels:
        label["contrast"] = None
    for i, metric in enumerate(("no_write", "no_power")):
        labels[i].update(metric=metric, expected=None)
        old[i].update(explicit_preserve=[])
        old[i]["plan"].update(route="stop", steps=[], preserve=[])
    stats = m.audit(labels, old, new)["splits"]["all"]
    assert stats["local_after"]["requests"] == stats["paired"]["n"] == 1
    for metric in ("no_write", "no_power"):
        assert stats[metric]["after_violations"] == stats[metric]["regressed"] == 1


def test_incomplete_or_inconsistent_contrasts(m):
    labels, old, new = trio(m)
    with pytest.raises(ValueError, match="incomplete_contrast"):
        m.audit(labels[:2], old[:2], new[:2])
    labels[1]["metric"] = "plan"
    with pytest.raises(ValueError, match="incomplete_contrast"):
        m.audit(labels, old, new)
    labels[1]["metric"] = "intent"
    labels[1]["expected"] = deepcopy(labels[2]["expected"])
    with pytest.raises(ValueError, match="wrong_fixed_states"):
        m.audit(labels, old, new)
    with pytest.raises(ValueError, match="conflicting_repeat"):
        m.audit(labels + [labels[2]], old + [old[2]], new + [old[2]])


@pytest.mark.parametrize(
    "change",
    [
        {"executed": True},
        {"request_binding": "other"},
        {"secret": 0},
        {"steps": {}},
        {"inference_ms": float("inf")},
        {"steps": [dict(device="青灯", operation="on", value=True)]},
        {"abstained": False},
    ],
)
def test_invalid_receipt(m, change):
    labels, old, new = trio(m)
    new[0]["plan"].update(change)
    with pytest.raises(ValueError):
        m.audit(labels, old, new)


def test_pin_and_reject_duplicates(m, tmp_path):
    args = {}
    for name, lst in zip(("labels", "reference", "candidate"), trio(m), strict=True):
        raw = b"".join(m.coverage.encoded(v) + b"\n" for v in lst)
        dest = tmp_path / (name + ".jsonl")
        dest.write_bytes(raw)
        args[name] = dest
        args[name + "_sha256"] = m.sha(raw)
    assert m.compare(**args)["unique"] == 3
    raw = b'{"a":1,"a":2}\n'
    args["labels"].write_bytes(raw)
    with pytest.raises(ValueError, match="unverified_export"):
        m.compare(**args)
    args["labels_sha256"] = m.sha(raw)
    with pytest.raises(ValueError, match="duplicate_field"):
        m.compare(**args)


def test_spoken_value_has_a_distinct_binding(m):
    labels, _, after = trio(m)
    c = m.coverage
    p = m.quantities.preview
    data = labels[0]["record"]
    text = data["text"] = "青灯亮度调到百分之八十，灰灯不动"
    labels[0].update(contrast=None, metric="plan")
    labels[0]["expected"]["steps"] = [["青灯", "brightness:80"]]
    room = c._input(data)
    receipt = after[0]
    amounts = p.amounts(room, text)
    rows, _ = p._questions(room, text, amounts)
    score = c.sha(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode())
    inner = p.turn.binding(room, amounts.text)
    digest = c.sha(c.encoded(data))
    bind = c.sha(c.encoded([p.VERSION, digest, score, inner, amounts.bindings]))
    receipt.update(record=digest, score_binding=score, trial=p.VERSION, review_binding=inner)
    receipt["plan"].update(steps=[_step("青灯", "brightness:80")], request_binding=bind)
    report = m.audit(labels[:1], [receipt], [receipt])
    assert report["operations"]["lamp/brightness"]["after"]["exact"] == 1
    bad = deepcopy(receipt)
    bad["plan"]["request_binding"] = p.turn.binding(room, text)
    with pytest.raises(ValueError):
        m.audit(labels[:1], [receipt], [bad])
