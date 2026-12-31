"""Catalog name evidence must not remove the user's location, negation, or quantities."""

from pathlib import Path

import pytest

from ldm import home_base as home


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_name_context as exp

    return exp, home.Room(
        "测试间",
        (
            home.Device("门廊灯", "lamp"),
            home.Device("桌灯", "lamp"),
            home.Device("感应器", "sensor"),
        ),
    )


@pytest.mark.parametrize("text", ["隔壁的门廊灯关掉", "不要开门廊灯", "门廊灯亮度调到55%"])
def test_arms_preserve_inputs_and_choice_indices(example, text):
    exp, room = example
    original, context, prefix = (exp.questions(room, text, arm=k) for k in exp.ARMS)
    assert len(original) == 3
    for (state, question), (facts, same), (untouched, longer) in zip(original, context, prefix, strict=True):
        assert state == untouched and state["用户原话"] == text
        assert question == same and question["options"] == longer["options"]
        assert longer["question"].endswith(question["question"])
        assert longer["question"] != question["question"]
        assert facts.pop("本房间已登记的完整设备名") == "门廊灯"
        assert facts.pop("地点核对")
        assert facts == state


@pytest.mark.parametrize("text", ["关灯", "打开门廊灯和桌灯", "看看感应器"])
def test_only_one_lamp_can_contribute_a_name(example, text):
    exp, room = example
    with pytest.raises(ValueError, match="single_registered_lamp_required"):
        exp.questions(room, text, arm="context")
    with pytest.raises(ValueError, match="unknown_name_experiment"):
        exp.questions(room, text, arm="other")
