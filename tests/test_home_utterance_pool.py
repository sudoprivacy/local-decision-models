import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_power_contrasts as training
import home_power_purpose_probe as last
import home_utterance_pool as pool


class Characters:
    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def encode(raw):
    return list(map(ord, "start\n" + json.dumps({"员工原话": raw}, ensure_ascii=False) + "\nquestion"))


@pytest.mark.parametrize("raw", ['先不动灯，改天吧', '写作“别动”', '把"换行\\\n"照抄', "别开🙂", " 晚些再说 "])
def test_exact_original_content_with_escaped_characters(raw):
    ids = encode(raw)
    t = Characters()
    start, end = pool.span(t, ids, raw)
    assert json.loads('"' + t.decode(ids[start:end]) + '"') == raw
    for other in (ids + ids, encode("other")):
        with pytest.raises(ValueError):
            pool.span(t, other, raw)


def test_offset_mismatch_and_token_mismatch_cannot_assign_features():
    class Modified(Characters):
        def __call__(self, text, **kwargs):
            row = super().__call__(text, **kwargs)
            row["input_ids"][0] = 0
            return row

    with pytest.raises(ValueError):
        pool.span(Modified(), encode("abc"), "abc")
    with pytest.raises(ValueError):
        pool.span(Characters(), encode(""), "")


def test_feature_views_have_expected_positions_and_do_not_keep_storage():
    x = torch.tensor([[[1., 1.], [3., 0.], [0., 4.], [5., 6.]]])
    y = pool.pool(x, (1, 3))
    x.zero_()
    np.testing.assert_allclose(y, [[5, 6], [0, 4], [.5, .5], [1.5, 2]])
    for bad in ((0, 5), (1, 1), (-1, 3)):
        with pytest.raises(ValueError):
            pool.pool(x, bad)


def test_independent_evaluation_has_no_utterance_overlap():
    fresh = last.unique(pool.independent_cases())
    held = last.unique([*training.unseen(), *last.withheld(), *fresh])
    train = training.training_split([("holdout", k, v) for k, v in held])
    assert len(fresh) == 120
    assert len(held) == 396
    assert len(train) == 1172
