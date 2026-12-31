"""The pair context experiment can add facts, never answers or new options."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_context as pair

    nodes = [
        dict(label=f"灯{i}", display_name=name, product_type=3, state={})
        for i, name in enumerate(("门口壁灯", "阅读灯", "灯带1", "灯带2"), 1)
    ]
    nodes.append(dict(label="电机", product_type=6, state={}))
    return pair, dict(room="样板房", registered_rooms=["样板房", "后厅"], snapshot=dict(devices=nodes))


@pytest.mark.parametrize(
    "text",
    [
        "开一下门口壁灯，阅读灯别动",
        "后厅的灯2和灯1关一下",
        "别调整阅读灯和门口壁灯",
        "灯带2开到30%亮度，再关灯带1",
        "打开阅读灯、门口壁灯和台扇",
    ],
)
def test_add_only_registered_facts_for_primary_batch(sample, text):
    m, doc = sample
    before = deepcopy(doc)
    raw = m.questions(doc, text, context=False)
    variant = m.questions(doc, text, context=True)
    assert doc == before and len(variant) == 4
    for (state, q), (other, choices) in zip(raw, variant, strict=True):
        assert q == choices and state["用户原话"] == text
        assert other.pop("本房间已登记的完整设备名") == list(state["点名对象"])
        assert other.pop("地点核对")
        assert other == state


@pytest.mark.parametrize(
    "text",
    [
        "开阅读灯",
        "电机和阅读灯关上",
        "关门口壁灯和门口壁灯",
        "开灯带1和灯带2和阅读灯",
        "关掉所有灯带和阅读灯",
    ],
)
def test_no_group_projection_or_invented_second_target(sample, text):
    m, doc = sample
    with pytest.raises(ValueError, match="two_individual_lamps_required"):
        m.questions(doc, text, context=True)
    with pytest.raises(ValueError, match="invalid_pair_experiment"):
        m.questions(doc, text, context=1)
