"""Offline replay and training unit tests, no connection to a gateway."""
from collections import Counter
from hashlib import sha256

import compare_lamp_power_confirmation as legacy
import numpy as np
import pytest
from home_lamp_confirmation_cases import sets
from home_lamp_confirmation_features import boundaries
from home_lamp_confirmation_probe import agree, load_confirmation, train, votes


def test_paired_names_are_not_two_positive_examples():
    rows = sets(vars(legacy))
    assert [len(v) for v in rows.values()] == [1260, 256, 305]
    for split in rows.values():
        labels = Counter(tag for tag, name, text in split)
        assert labels["on"] == labels["swapped"] > 0
        for i, (tag, name, text) in enumerate(split):
            if tag == "on":
                assert split[i + 1][0] == "swapped" and split[i + 1][2] == text
                assert split[i + 1][1] != name and name in text


def test_no_cross_role_reuse():
    with pytest.raises(ValueError):
        sets(dict(LAMPS=["北面的落地灯", "庭院灯"], ALLOW=["开{}"], DENY=["关{}"]))


class Tokenizer:
    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def __call__(self, raw, **kwargs):
        return {"input_ids": list(map(ord, raw)), "offset_mapping": [(i, i + 1) for i in range(len(raw))]}


def test_boundary_is_selected_from_the_frame_only():
    import json
    state = {"员工原话": '请打开"灯"', "设备当前电源": "关", "选中灯具": "灯"}
    frame = json.dumps(state, ensure_ascii=False)
    text = "前文 " + frame + " 问题"
    start, end, state_end = boundaries(Tokenizer(), list(map(ord, text)), state)
    assert text[start:end] == json.dumps(state["员工原话"], ensure_ascii=False)[1:-1]
    assert text[state_end] == "}"
    for bad in (text + frame, text.replace("选中灯具", "名字")):
        with pytest.raises(ValueError):
            boundaries(Tokenizer(), list(map(ord, bad)), state)


def test_each_order_and_each_view_has_an_independent_veto():
    all_yes = np.ones((1, 2, 3, 3), dtype=bool)
    for order in range(2):
        for view in range(3):
            picks = all_yes.copy()
            picks[0, order, 0, view] = False
            assert agree(picks).all()
            picks[0, order, 1, view] = False
            assert agree(picks)[0, order] == np.bool_(False)
            assert agree(picks)[0, 1 - order]
    with pytest.raises(ValueError):
        agree(all_yes.astype(float))


def test_fit_and_score_are_separate_and_frozen(tmp_path):
    x = np.random.default_rng(4).normal(size=(9, 2, 3, 3, 4096)).astype(np.float32)
    y = ["on", "swapped", "other"] * 2
    heads = train(x[:6], y)
    assert agree(votes(x[:6], heads)).all(axis=1).tolist() == [True, False, False] * 2
    scored = votes(x[6:], heads)
    assert np.array_equal(scored[:1], votes(x[6:7], heads))
    file = tmp_path / "test.npz"
    np.savez(file, **heads)
    restored = load_confirmation(file, sha256(file.read_bytes()).hexdigest())
    assert np.array_equal(scored, votes(x[6:], restored))
    with pytest.raises(ValueError):
        load_confirmation(file, "0" * 64)
    with pytest.raises(ValueError):
        train(x[:6], ["on"] * 6)
    with pytest.raises(ValueError):
        votes(x[:, :1], heads)
    x[3, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        votes(x, heads)
    with pytest.raises(ValueError):
        train(x[:6], y)


def test_tied_scores_do_not_accept_a_request():
    x = np.ones((1, 2, 3, 3, 4096))
    heads = {}
    for layer in range(3):
        for view in range(3):
            for order in range(2):
                key = f"{layer}{view}{order}"
                heads["c" + key] = np.zeros(4096)
                heads["w" + key] = np.ones((4096, 2 if view == 2 else 3))
    assert not votes(x, heads).any()
