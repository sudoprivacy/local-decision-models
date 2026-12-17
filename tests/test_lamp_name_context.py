import json

import pytest
from home_lamp_name_context import capture, context, name_bounds, offsets


class CharacterTokens:
    def decode(self, ids, **kw):
        return "".join(map(chr, ids))

    def __call__(self, text, **kw):
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_exact_escaped_offsets_and_existing_views():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from home_utterance_pool import pool, span

    raw, name = '帮忙"关"一下\n蓝牙"灯"的语音', '蓝牙"灯"'
    ids = list(map(ord, "hi" + json.dumps({"员工原话": raw}, ensure_ascii=False) + "bye"))
    tokenizer = CharacterTokens()
    hidden = torch.arange(len(ids) * 8, dtype=torch.float32).reshape(1, len(ids), 8)
    prior = pool(hidden, span(tokenizer, ids, raw))[:3]
    existing, ranges, tokens = capture(raw, ids, hidden, tokenizer)
    assert np.array_equal(existing, prior)
    left, right = name_bounds(raw, name, ranges)
    text = json.dumps(raw, ensure_ascii=False)[1:-1]
    assert text[left:right] == json.dumps(name, ensure_ascii=False)[1:-1]
    views = context(raw, name, ranges, tokens)
    assert np.array_equal(views[1], tokens[right:].mean(axis=0))
    assert np.array_equal(views[2], tokens[right])
    assert context(raw, "其他灯", ranges, tokens) is None
    with pytest.raises(ValueError):
        offsets(tokenizer, ids + ids, raw)
    with pytest.raises(ValueError):
        capture(raw, ids[:-1], hidden, tokenizer)


def test_subwords_covering_a_boundary_and_multiple_mentions():
    np = pytest.importorskip("numpy")
    assert name_bounds("关床头灯", "床头灯", [(0, 1), (1, 3), (3, 4)]) == (1, 3)
    assert name_bounds("关床头灯", "床头灯", [(0, 2), (2, 4)]) == (0, 2)
    assert name_bounds("关灯带再开灯带", "灯带", []) is None
    assert name_bounds("关闭卧室灯", "", []) is None
    vec = np.eye(2)
    assert context("关灯", "灯", [(0, 1), (1, 2)], vec).tolist() == [[1.0, 0.0]] * 3
    assert context("关灯", "关灯", [(0, 1), (1, 2)], vec) is None
    with pytest.raises(ValueError):
        context("开灯", "灯", [(0, 1)], vec)
    with pytest.raises(ValueError):
        name_bounds("关灯", "灯", [(0, 1)])


def test_observation_is_bound_to_one_complete_name():
    from home_lamp_name_context import selected_name

    lamps = [dict(label="a", display_name="灯带1", product_type=3),
             dict(label="b", display_name="灯带12", product_type=3),
             dict(label="c", display_name="壁灯", product_type=3, demo_lamp=True),
             dict(label="d", display_name="阅读壁灯", product_type=3)]
    assert selected_name("关闭灯带12", "b", lamps) == "灯带12"
    assert selected_name("关闭灯带12", "a", lamps) is None
    assert selected_name("关闭灯带123", "b", lamps) is None
    assert selected_name("打开阅读壁灯", "d", lamps) == "阅读壁灯"
    assert selected_name("打开阅读壁灯", "c", lamps) is None
    assert selected_name("关掉办公室演示灯", "c", lamps) == "办公室演示灯"
    assert selected_name("关闭壁灯，灯带1别动", "c", lamps) is None
    assert selected_name("关闭壁灯，打开壁灯", "c", lamps) is None
    assert selected_name("关闭壁灯", "c", [*lamps, dict(label="e", display_name="壁灯", product_type=3)]) is None
    assert selected_name("把灯打开", "a", lamps) is None
