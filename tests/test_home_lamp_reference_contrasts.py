import json
from collections import Counter, defaultdict

import pytest

from home_lamp_reference_contrasts import comparisons, training_rows
from home_lamp_relation import reference_options, relation_questions


@pytest.mark.parametrize(("held", "count"), [(False, 96), (True, 64)])
def test_each_reference_has_two_inventory_orders_and_both_verbs(held, count):
    cases = list(comparisons(held=held))
    assert len(cases) == len(set(cases)) == count
    orders = defaultdict(list)
    for raw, names, relation, reference in cases:
        orders[raw, relation, reference].append(names)
        assert reference in reference_options(names)
        assert (raw.replace("打开", "关闭"), names, relation, reference) in cases
        assert (raw.replace("关闭", "打开"), names, relation, reference) in cases
    assert all(len(v) == 2 and v[0] == v[1][::-1] for v in orders.values())
    assert Counter((t, len(r)) for _, _, t, r in cases) == {
        (t, n): count // 4 for t in ("only", "except") for n in (1, 2)}


def test_shuffled_labels_recover_exact_references_and_scope():
    rows = training_rows([], [])
    assert rows == training_rows([], []) and len(rows) == 192
    result = Counter()
    for row in rows:
        (item,) = row["questions"]
        result[row["state"], item["question"], item["options"][item["gold"]]] += 1
    for text, names, scope, ref in comparisons():
        specs = relation_questions(text, list(names), reference_options(names))
        for (state, q, choices), truth in zip(specs, (scope, ref), strict=True):
            result[json.dumps(state, ensure_ascii=False), q, choices[truth]] -= 1
    assert all(n == 0 for n in result.values())


def test_evaluation_room_and_text_are_excluded():
    raw, names, *_ = next(comparisons())
    with pytest.raises(ValueError, match="overlap"):
        training_rows([raw], [])
    with pytest.raises(ValueError, match="overlap"):
        training_rows([], [names[1]])
