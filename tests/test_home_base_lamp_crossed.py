from collections import Counter, defaultdict
from itertools import combinations

import pytest
from home_base_lamp_crossed import crossed
from home_base_lamp_mentions import ROLES

NAMES = ("甲灯", "乙灯", "丙灯", "丁灯")


def mask(text):
    for name in NAMES:
        text = text.replace(name, "#")
    return tuple(sorted(text.split("，")))


def test_no_shared_template_in_any_name_or_order():
    a, b = (list(crossed(NAMES, split=s)) for s in ("train", "test"))
    assert len(a) == 336 and len(b) == 192
    assert len({x.text for x in a + b}) == 528
    assert not {mask(x.text) for x in a} & {mask(x.text) for x in b}
    for x in a + b:
        assert [int(n in x.text) for n in NAMES] == [int(v != 0) for v in x.roles]
        assert sum(v != 0 for v in x.roles) == 2
        assert all(v in (0, 1, 3, 4) for v in x.roles)


@pytest.mark.parametrize("split", ["train", "test"])
def test_factorial_crossing_and_shared_verbs(split):
    families = defaultdict(list)
    for x in crossed(NAMES, split=split):
        families[x.family].append(x)
    for name, items in families.items():
        assert len(items) == 12
        if name.startswith("shared"):
            assert Counter(
                (tuple(n for n, v in zip(NAMES, x.roles, strict=True) if v), tuple(v for v in x.roles if v))
                for x in items
            ) == Counter((pair, (state, state)) for pair in combinations(NAMES, 2) for state in (3, 4))
        else:
            by_text = {x.text: x.roles for x in items}
            for x in items:
                assert by_text["，".join(reversed(x.text.split("，")))] == x.roles
            groups = [{ROLES[x.roles[j]] for x in items} for j in range(4)]
            assert {"on", "off"} in groups and {"on", "off", "preserve"} in groups
            assert Counter(x.roles for x in items).most_common() == [(x.roles, 2) for x in items[::2]]


def test_names_and_split_checked():
    with pytest.raises(ValueError, match="overlapping_lamp_names"):
        list(crossed(("灯", *NAMES[1:]), split="train"))
    with pytest.raises(ValueError, match="invalid_split"):
        list(crossed(NAMES, split="dev"))
