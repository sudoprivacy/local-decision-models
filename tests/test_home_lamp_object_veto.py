"""The second object decision can only withhold a surviving lamp command."""

import hashlib

import home_decision_worker as worker
import numpy as np
import pytest
from home_lamp_object_guard import review_lamp_object
from test_home_lamp_object_worker import profile


@pytest.mark.parametrize("direction", ["turn_on", "turn_off"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("first,second", [(False, True), (True, False), (True, True), (False, False)])
def test_both_objects_must_permit_the_same_proposal(monkeypatch, direction, first, second, grouped):
    text = "请把展厅灯的照明" + ("打开" if direction == "turn_on" else "关闭")
    devices = [{"product_type": 3, "display_name": "展厅灯", "label": "灯一"}]
    original = dict(mode="advice", target="灯一", executed=False, action=direction,
                    model="test", observed_at="fixture", inference_ms=42)
    if grouped:
        original.update(target="group", members=["灯一"], group="subset")
    primary, veto = object(), object()
    seen = []

    def projections(features, bundle):
        seen.append(bundle)
        flag = first if bundle is primary else second
        return [1.0 if flag else -1.0] * 3

    monkeypatch.setattr("home_power_speech_probe.margins", projections)
    mentions = [(text, [(i, i+1) for i in range(len(text))], np.ones((len(text), 4)))]
    result = review_lamp_object(original, text, devices, mentions, primary, veto=veto)
    assert seen == ([primary] if first else [primary, veto])
    assert not result["executed"] and result["observed_at"] == "fixture"
    if first or second:
        assert result["action"] == "clarify" and result["target"] is None
        assert not result.get("members") and not result.get("group")
    else:
        assert result is original


def test_group_review_requires_a_unique_named_member_and_the_opt_in_model():
    proposal = dict(target="group", action="turn_on", members=["甲"], mode="advice", executed=False)
    room = [dict(label="甲", display_name="入口灯", product_type=3)]
    assert review_lamp_object(proposal, "开入口灯", room, [], None) is proposal
    for members in ([], ["乙"], ["甲", "乙"]):
        group = dict(proposal, members=members)
        assert review_lamp_object(group, "开入口灯", room, [], None, veto=object()) is group


@pytest.mark.parametrize("bad", ["absent", "mismatch", "reuse", "missing", None])
def test_secondary_projection_binding(tmp_path, bad):
    config = profile(tmp_path)
    pins = config["lamp_object_veto"] = {}
    for key in reversed(worker.OBJECT_VIEWS):
        path = tmp_path / f"lamp-object-veto-{key}.npz"
        path.write_bytes(path.name.encode())
        pins[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    if bad == "absent":
        del config["lamp_object_review"]
    elif bad == "mismatch":
        path.write_bytes(b"changed")
    elif bad == "reuse":
        source = tmp_path / "lamp-object-review-outside.npz"
        path.write_bytes(source.read_bytes())
        pins["outside"] = config["lamp_object_review"]["outside"]
    elif bad == "missing":
        del pins["boundary"]
    if bad:
        with pytest.raises(ValueError):
            worker.task_review(tmp_path, config)
        return
    mounts, flags = worker.task_review(tmp_path, config)
    names = [f"/app/lamp-object-veto-{k}.npz" for k in worker.OBJECT_VIEWS]
    assert flags[-8:] == ["--lamp-object-veto", *names, "--lamp-object-veto-sha256",
                          *(pins[k] for k in worker.OBJECT_VIEWS)]
    assert [(dest, rw) for _, dest, rw in mounts[-3:]] == [(name, False) for name in names]
