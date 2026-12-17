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


def test_context_review_is_bound_and_can_only_abstain():
    np = pytest.importorskip("numpy")
    from home_lamp_name_context import review_single_feature as review

    raw = "关闭走道灯的提醒"
    devices = [dict(label="A", product_type=3, display_name="走道灯")]
    row = dict(mode="advice", model="sample", target="A", action="turn_off", observed_at="sample",
               executed=False, inference_ms=7)
    tokens = np.ones((len(raw), 4096))
    mentions = [(raw, [(i, i + 1) for i in range(len(raw))], tokens)]
    heads = [(np.zeros(4096), np.ones(4096))] * 3
    result = review(row, raw, devices, mentions, heads)
    assert result == {**row, "target": None, "action": "clarify"}
    assert row["action"] == "turn_off"
    for variant in [dict(action="hold"), dict(action="read"), dict(target="B"),
                    dict(target="group", members=["A"]), dict(target=None), dict(action="brightness")]:
        prior = {**row, **variant}
        assert review(prior, raw, devices, [], heads) is prior
    for invalid in ([], mentions * 2, [("old", *mentions[0][1:])]):
        with pytest.raises(ValueError):
            review(row, raw, devices, invalid, heads)
    with pytest.raises(ValueError):
        review({**row, "executed": True}, raw, devices, mentions, heads)


def test_real_scorer_never_rewrites_or_repeats_the_utterance(monkeypatch):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    import home_room_request_purpose as purpose
    from home_decision_provider import Scorer
    from home_jev_choice_readout import purpose_collector

    scorer = object.__new__(Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True)
    scorer.utterance_tokenizer = CharacterTokens()
    center = np.zeros(4096)
    power = np.zeros((4096, 4))
    power[:, 1] = 1
    scorer.power_veto = center, power
    scorer.utterance_readouts = [scorer.power_veto] * 2
    scorer.lamp_task_readouts = [(center, -np.ones(4096))] * 3
    raw = '把"床头灯"的定时关了吧'
    expected = purpose.purpose_question(raw)
    devices = [dict(label="A", product_type=3, display_name="床头灯")]
    snapshot = dict(observed_at="now", completed_power_changes=[], latest_change=None, devices=devices)
    ids = torch.tensor([list(map(ord, json.dumps({"员工原话": raw}, ensure_ascii=False)))])
    hidden = torch.ones((1, ids.shape[1], 4096))
    calls = []

    def choose(state, prompt, options, **role):
        assert role == {"purpose": True, "require_full_input": True}
        assert state == expected[0] and prompt["question"] == expected[1]
        assert options == list(expected[2])
        calls.append(state)
        purpose_collector.get()(hidden, ids)
        return "sample", 3

    def select(text, room, *args, choose_purpose, **kwargs):
        assert text == raw and room["devices"] == devices
        choose_purpose(*purpose.purpose_question(text))
        return dict(action="turn_off", target="A", inference_ms=3)

    scorer.choose = choose
    monkeypatch.setattr(purpose, "select_purpose_action", select)
    baseline = scorer.observed_room(raw, snapshot)
    assert baseline["action"] == "turn_off" and baseline["target"] == "A"
    for sign, action in ((1, "clarify"), (-1, "turn_off")):
        scorer.lamp_feature_readouts = [(center, sign * np.ones(4096))] * 3
        out = scorer.observed_room(raw, snapshot)
        assert out["action"] == action
        assert out == ({**baseline, "target": None, "action": "clarify"} if sign > 0 else baseline)
        assert purpose_collector.get() is None
    assert len(calls) == 3


@pytest.mark.parametrize("field", ["lamp_feature_veto", "lamp_feature_veto_sha256"])
def test_feature_review_requires_existing_review_and_pinned_files(field):
    from types import SimpleNamespace

    from home_decision_provider import Scorer

    with pytest.raises(ValueError, match="Task review needs"):
        Scorer(SimpleNamespace(**{field: ["a", "b", "c"]}))


def test_context_is_request_scoped_on_failed_inference():
    torch = pytest.importorskip("torch")
    from home_jev_choice_readout import purpose_collector
    from home_power_veto import capture_one

    raw = "关掉床头灯"
    ids = torch.tensor([list(map(ord, json.dumps({"员工原话": raw}, ensure_ascii=False)))])
    x = torch.ones((1, ids.shape[1], 4096))
    mentions, buff = [], []
    with pytest.raises(RuntimeError, match="interrupted"):
        with capture_one(buff, raw, CharacterTokens(), mentions=mentions):
            purpose_collector.get()(x, ids)
            raise RuntimeError("interrupted")
    assert purpose_collector.get() is None
    assert len(mentions) == len(buff) == 1
    with pytest.raises(ValueError, match="fresh lamp context"):
        with capture_one([], raw, CharacterTokens(), mentions=mentions):
            pytest.fail("reused a stale capture")
    with capture_one([], raw, CharacterTokens(), mentions=[]):
        purpose_collector.get()(x, ids)
    assert purpose_collector.get() is None
