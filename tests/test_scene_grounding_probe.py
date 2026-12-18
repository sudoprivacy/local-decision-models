"""Isolation and invariants for the offline scene-intent experiment."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scene_grounding_cases import fresh_rows, training_rows
from scene_grounding_probe import paired_scores, spans, vote


def test_freeze_titles_utterances_and_same_words_with_opposite_labels():
    train, fresh = list(training_rows()), list(fresh_rows())
    assert Counter(r[1] for r in train) == {"now": 240, "version": 96, "partial": 96, "other": 128}
    assert Counter(r[1] for r in fresh) == {
        "now": 30, "version": 30, "registered": 30, "partial": 30, "other": 120,
    }
    for col in (0, 2):
        assert {r[col] for r in train}.isdisjoint(r[col] for r in fresh)
    for rows, opposite in ((train, 48), (fresh, 30)):
        by_text = defaultdict(dict)
        for title, label, text in rows:
            assert title in text and title not in by_text[text]
            by_text[text][title] = label
        pairs = [v for v in by_text.values() if len(v) > 1]
        assert len(pairs) == opposite
        for pair in pairs:
            assert len(pair) == 2
            shorter, longer = sorted(pair, key=len)
            assert shorter in longer
            assert pair[shorter] == "version" and pair[longer] in ("now", "registered")


class Tokenizer:
    @staticmethod
    def decode(ids, **kwargs):
        return "".join(map(chr, ids))

    @staticmethod
    def __call__(text, **kwargs):
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_spans_follow_serialized_fields_not_embedded_title():
    state = {"用户原话": '帮我运行“电视"模式”', "可用场景名称": ['电视"模式']}
    encoded = json.dumps(state, ensure_ascii=False)
    source = "start" + encoded + "end"
    pieces = spans(Tokenizer(), list(map(ord, source)), state)
    assert [json.loads(source[i:j]) for i, j in pieces] == list(state.values())
    for invalid in (source + encoded, source[:10]):
        with pytest.raises(ValueError):
            spans(Tokenizer(), list(map(ord, invalid)), state)


def test_held_rows_do_not_change_fit_or_other_predictions():
    random = np.random.default_rng(2)
    train = random.normal(size=(20, 3, 3, 12))
    samples = random.normal(size=(4, 3, 3, 12))
    y = ["now", "version", "partial", "other"] * 5
    expected = paired_scores(train, y, samples)
    assert expected.shape == (4, 3, 5)
    np.testing.assert_allclose(paired_scores(train, y, samples[::-1]), expected[::-1], atol=1e-6)
    samples[1:] *= -1000
    np.testing.assert_allclose(paired_scores(train, y, samples)[0], expected[0], atol=1e-6)
    for invalid in (train * 0, np.full_like(train, np.nan)):
        with pytest.raises(ValueError):
            paired_scores(invalid, y, samples)


def test_both_outputs_required_and_ties_abstain():
    scores = np.array([[1, 0, 0, 0, 1], [1, 1, 0, 0, 1], [1, 0, 0, 0, 0]], dtype=float)
    assert vote(scores) == 1
    scores[1, 1] = 0
    assert vote(scores) == 2
    scores[2, 4] = 1
    assert vote(scores) == 3
    scores[2, 4] = np.nan
    with pytest.raises(ValueError):
        vote(scores)


def test_compiled_readout_preserves_direct_scores():
    from compare_scene_grounding import compile_readout, readout

    rng = np.random.default_rng(27)
    x = rng.normal(size=(48, 3, 3, 14))
    labels = ["other", "version", "now", "partial"] * 12
    samples = rng.normal(size=(36, 3, 3, 14))
    expected = paired_scores(x, labels, samples)
    model = compile_readout(x, labels)
    assert [readout(h, model) for h in samples] == [vote(s) for s in expected]
    with pytest.raises(ValueError):
        readout(samples[0, :, :1], model)
    with pytest.raises(ValueError):
        readout(model[0], model)
    with pytest.raises(ValueError):
        compile_readout(x * 0, labels)


@pytest.mark.parametrize("change", ["none", "delegate", "intent", "title", "device", "two",
                                    "twice", "unseen", "title_only", "disagreement", "tie"])
def test_only_reconsider_an_unresolved_title(change):
    from compare_scene_grounding import rescue_eligible

    words = {"twice": "运行春季灯光还是春季灯光", "unseen": "执行第二个", "title_only": "春季灯光"}
    scenes = [{"name": "春季灯光"}]
    if change == "two":
        scenes.append({"name": "夜间灯光"})
    votes = [change != "intent", "known" if change == "title" else None,
             "devices" if change == "device" else "scene"]
    if change == "tie":
        votes.pop()
    ok = rescue_eligible(words.get(change, "能帮我运行春季灯光吗"), scenes,
                         "delegate" if change == "delegate" else "clarify_scene",
                         votes, 2 if change == "disagreement" else 3)
    assert ok is (change == "none")
