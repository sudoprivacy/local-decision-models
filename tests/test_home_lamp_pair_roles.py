from itertools import combinations, product
from unicodedata import normalize

import numpy as np
import pytest
from compare_lamp_preserve_pairs import CASES, REPHRASED
from home_lamp_layer_review import load_pair_roles, load_review, review_layers
from home_lamp_layer_training import fit_pair_roles, fit_review, save_review
from home_lamp_pair_cases import TRAIN, UNSEEN, batches
from home_lamp_pair_roles import narrow, pair_positions


def test_two_names_follow_speech_order_not_inventory_or_substring_order():
    assert pair_positions("打开L2，L1照旧", ["L1", "L2", "L3"]) == (1, 0)
    assert pair_positions("L1放着，L2给我开一下", ["L1", "L2", "L3"]) == (0, 1)
    for raw in ["L1 L1 L2", "L1", "L2 L3 L1", "L10 L2"]:
        assert pair_positions(raw, ["L1", "L2", "L3"]) is None
    for names in (["L1", "L1"], ["L1", "L"], ["L1", "L2", "L"], ["L1", ""]):
        assert pair_positions("L1和L2", names) is None


def test_narrow_is_never_an_authority_to_expand_or_reverse():
    names = ["A", "B", "C", "D"]
    choices = ["turn_on", "turn_off", "preserve", "unclear"]
    for pair in ("AB", "BA", "CD", "AD", "not named"):
        for votes in product(choices, repeat=4):
            for role in ("first/on", "second/off", "both/on", "hold/hold", None):
                result = narrow(pair, names, votes, role)
                for original, reviewed in zip(votes, result, strict=True):
                    assert reviewed in (original, "preserve", "unclear")
                if "unclear" in votes or pair == "not named":
                    assert list(votes) == result


def test_correct_candidate_must_agree_with_original_direction():
    names = ["B", "A", "C"]
    votes = ["turn_off", "turn_off", "preserve"]
    assert narrow("AB", names, votes, "first/off") == ["preserve", "turn_off", "preserve"]
    assert narrow("AB", names, votes, "second/off") == ["turn_off", "preserve", "preserve"]
    assert narrow("AB", names, votes, "both/off") == votes
    for p in (None, "first/on", "hold/hold"):
        assert narrow("AB", names, votes, p) == ["unclear"] * 3
    assert narrow("AB", names, ["turn_off", "preserve", "preserve"], "both/off") == ["unclear"] * 3
    assert narrow("AB", names, ["preserve", "preserve", "turn_on"], "hold/hold") == [
        "preserve", "preserve", "turn_on"]
    with pytest.raises(ValueError):
        narrow("AB", names, votes, "wrong/on")


def test_do_not_accept_a_mixture_of_named_and_extra_targets():
    names = ["A", "B", "C", "D"]
    for votes in (["turn_on", "turn_on", "turn_on", "preserve"],
                  ["preserve", "turn_off", "turn_off", "turn_off"]):
        for role in (None, "both/on", "second/off", "hold/hold"):
            assert narrow("BA", names, votes, role) == ["unclear"] * 4
    excluded = ["preserve", "preserve", "turn_on", "turn_on"]
    assert narrow("BA", names, excluded, None) == excluded


def test_ordered_pair_tasks_have_unseen_names_and_separate_examples():
    data = batches()
    assert [len(v) for v in data.values()] == [1896, 360]
    assert not {name for pair in TRAIN for name in pair} & {name for pair in UNSEEN for name in pair}
    for group in data.values():
        assert all(s.index(a) < s.index(b) for _, _, a, b, s in group)
        assert len({(scope, direction) for scope, direction, *_ in group}) == 7


def test_replacing_names_cannot_leak_phrases_across_the_four_sets():
    def skeleton(raw, first, second):
        text = normalize("NFKC", raw.replace(first, "Q").replace(second, "X"))
        return "".join(c for c in text.casefold() if c.isalnum())

    patterns = [{skeleton(s, a, b) for _, _, a, b, s in rows} for rows in batches().values()]
    patterns.extend({skeleton(s.format("Q", "X"), "Q", "X") for _, _, s in rows}
                    for rows in (CASES, REPHRASED))
    assert [len(group) for group in patterns] == [158, 60, 16, 20]
    for left, right in combinations(patterns, 2):
        assert left.isdisjoint(right)


def test_scope_and_pair_heads_are_not_interchangeable(tmp_path):
    labels = [*product(("first", "second", "both"), ("on", "off")), ("hold", "hold")]
    data = np.eye(7, 4096, dtype=np.float32)[:, None, None, :].repeat(3, axis=1).repeat(3, axis=2)
    path = tmp_path / "pair.npz"
    digest = save_review(path, fit_pair_roles(data, labels))
    heads = load_pair_roles(path, digest)
    with pytest.raises(ValueError):
        load_review(path, digest)
    with pytest.raises(ValueError):
        fit_review(data, labels)
    assert [review_layers(x, heads) for x in data] == [s + "/" + d for s, d in labels]
