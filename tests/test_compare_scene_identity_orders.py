import pytest
from compare_scene_identity import GROUPS, TITLES
from compare_scene_identity_orders import (
    MODES,
    NEW_GROUPS,
    NEW_TITLES,
    comparisons,
    retains,
    review_batches,
    summarize,
)


def test_matrix_and_question_order():
    assert set(TITLES).isdisjoint(NEW_TITLES)
    assert set(sum(GROUPS.values(), ())).isdisjoint(sum(NEW_GROUPS.values(), ()))
    rows = list(comparisons())
    assert len(rows) == len({row[-1] for row in rows}) == 252
    for part, _i, _j, tag, title, raw in rows:
        options = {"test": "something"}
        batches = review_batches(raw, title, options)
        if title == raw:
            assert (part, tag) == ("before", "original") and not batches
            continue
        assert batches["pair"][:1] == batches["single"]
        assert batches["detail"] == [({"员工原话": raw}, "员工指的是哪项具体操作？", options), *batches["pair"]]
        original, reverse = batches["pair"]
        assert original[:2] == reverse[:2]
        assert list(original[-1].items()) == list(reversed(reverse[-1].items()))


@pytest.mark.parametrize("mode,count", zip(MODES, (1, 2, 3)))
def test_order_comparison_fails_closed(mode, count):
    votes = ["original"] * count
    if mode == "detail":
        votes[0] = "unrelated"
    assert retains(mode, votes)
    assert not retains(mode, [])
    assert not retains(mode, votes[:-1])
    assert not retains(mode, [*votes[:-1], "different"])


def test_only_review_nominations_and_never_count_a_hold_as_a_run():
    rows = []
    for k, (part, i, j, group, title, raw) in enumerate(comparisons()):
        row = dict(k=k, part=part, i=i, j=j, tag=group, purpose="operate", route="run_scene")
        row.update({mode: None if title == raw else [True, 100] for mode in MODES})
        rows.append(row)
    rows[0].update(route="delegate", purpose="na")
    rows[3]["pair"][0] = False
    rows[-1].update(purpose="hold")
    report, latency = summarize(reversed(rows))
    assert report["before"]["original"]["operate"] == dict(before=59, single=59, pair=58, detail=59)
    assert report["new"]["control"]["hold"]["before"] == 1
    assert report["new"]["control"]["operate"]["before"] == 23
    assert latency == dict.fromkeys(MODES, 100)
    for invalid in (rows[:-1], [*rows, rows[0]], [dict(rows[0], part="new"), *rows[1:]],
                    [*rows[:-1], dict(rows[-1], pair=None)], [*rows[:-1], dict(rows[-1], single=[True, -1])]):
        with pytest.raises(ValueError):
            summarize(invalid)
