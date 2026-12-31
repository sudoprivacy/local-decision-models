"""The landmark experiment never chooses an action or reads an expected plan."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_landmark_review

    return home_base_landmark_review


def model(api, label, strength=8.0):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        m = api.spans.Tagger(("甲",))
        for v in m.parameters():
            v.zero_()
        m.project.bias[label] = strength
        return m.eval()


def panel(api):
    return tuple(model(api, api.place.HERE, value) for value in (4, 5, 6))


def room(api):
    h = api.spans.h
    return h.Room("甲室", (h.Device("顶灯", "lamp"), h.Device("壁灯", "lamp"), h.Device("帘子", "curtain")))


def test_frozen_reviewers_and_no_duplicate_location_vote(api):
    a, b = model(api, 0), model(api, 1)
    with pytest.raises(ValueError, match="frozen_omission"):
        api.build(a.train(), b, panel(api))
    with pytest.raises(ValueError, match="distinct_landmark"):
        api.build(a.eval(), a, panel(api))
    with pytest.raises(ValueError, match="duplicate_place"):
        api.build(a, b, (a, a, b))
    choose = api.build(a, b, panel(api))
    with torch.no_grad():
        b.project.bias.zero_()
    # The frozen copy still detects an extra device. A known name alone is masked.
    assert choose(room(api), "顶灯壁灯") is api.Arm.ORIGINAL
    assert choose(room(api), "台灯顶灯壁灯") is api.Arm.LANDMARK


@pytest.mark.parametrize("text", ["只开顶灯", "顶灯还有顶灯", "顶灯帘子", "顶灯壁灯顶灯", "设备状态"])
def test_limited_to_two_distinct_lamp_mentions(api, text):
    choose = api.build(model(api, 0), model(api, 1), panel(api))
    assert choose(room(api), text) is api.Arm.ORIGINAL


@pytest.mark.parametrize("i", range(3))
@pytest.mark.parametrize("position", range(3))
def test_one_dissent_on_either_name_or_overall_preserves_original(api, monkeypatch, i, position):
    choose = api.build(model(api, 1), model(api, 2), panel(api))
    text = "顶灯照旧，打开窗旁的壁灯"
    assert choose(room(api), text) is api.Arm.LANDMARK
    votes = [[api.place.HERE] * 3 for _ in range(3)]
    votes[i][position] = api.place.OTHER
    responses = iter(map(tuple, votes))
    monkeypatch.setattr(api.place, "predict", lambda *_: [next(responses)])
    assert choose(room(api), text) is api.Arm.ORIGINAL


def test_cannot_clear_two_mentions_on_one_strong_context_score(api):
    row = api.spans.encode(room(api), "柜门顶灯窗壁灯")
    marks = ((0, 2), (4, 5))
    probs = torch.zeros(len(row.symbols), 3, dtype=torch.float64)
    probs[:, api.spans.CONTEXT] = 1
    assert api._select(row, marks, probs) is api.Arm.LANDMARK
    for position in (0, 1, 3):
        changed = probs.clone()
        changed[position] = torch.tensor([0.11, 0.0, 0.89])
        assert api._select(row, marks, changed) is api.Arm.ORIGINAL
    probs[3] = torch.tensor([0, 1, 0])
    assert api._select(row, marks[:1], probs) is api.Arm.ORIGINAL
    with pytest.raises(ValueError, match="invalid_landmark"):
        api._select(row, marks, probs[:-1])
    probs[0, 0] = torch.nan
    with pytest.raises(ValueError, match="invalid_landmark"):
        api._select(row, marks, probs)


def test_low_support_does_not_create_a_new_alarm(api):
    choose = api.build(model(api, 0), model(api, 1, 3), panel(api))
    assert choose(room(api), "甲顶灯壁灯") is api.Arm.ORIGINAL
