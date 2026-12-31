"""Checks for the isolated cancellation comparison. No expected utterance labels here."""

from pathlib import Path

import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_cancel

    return home_base_cancel


@pytest.fixture
def tasks(lab):
    return (
        lab.Task("甲灯", True, 15, ("乙灯",)),
        lab.Task("乙灯", False, 5),
        lab.Task("甲灯", True, 15, ("乙灯",)),
    )


def scores(rows, *codes):
    return [[float(n == code) for n in r["codes"]] for r, code in zip(rows, codes, strict=True)]


def test_order_and_duplicate_content(lab, tasks):
    rows = lab.batch("原话", tasks)
    assert len(rows) == 6 and all(r["state"] == rows[0]["state"] for r in rows)
    assert rows[1]["codes"] == [0, 1, 2, 3] and rows[2]["codes"] == [3, 2, 1, 0]
    forward = rows[1]["question"]["options"]
    assert forward == rows[2]["question"]["options"][::-1]
    assert len(set(forward)) == 4 and "保持乙灯不变" in forward[1]
    assert "最早" in forward[1] and "最后" in forward[3]
    assert "关闭乙灯" in forward[2]
    assert rows[0]["state"]["用户原话"] == "原话"
    for size in (1, 2, 3):
        subset = tasks[:size]
        rows = lab.batch("原话", subset)
        for index in range(1, size + 1):
            p = scores(rows, 1, index, index, *[int(i == index) for i in range(1, size + 1)])
            assert lab.compare("原话", subset, p)["strict"] == index


@pytest.mark.parametrize(
    "codes",
    [(0, 1, 1, 1, 0, 0), (1, 1, 2, 1, 0, 0), (1, 1, 1, 1, 1, 0), (1, 3, 3, 1, 0, 0), (1, 0, 0, 1, 0, 0)],
)
def test_abstain_on_conflict(lab, tasks, codes):
    p = scores(lab.batch("原话", tasks), *codes)
    assert lab.compare("原话", tasks, p)["strict"] == 0


@pytest.mark.parametrize("slot", range(6))
def test_tie_does_not_count_as_evidence(lab, tasks, slot):
    p = scores(lab.batch("原话", tasks), 1, 1, 1, 1, 0, 0)
    p[slot] = [1 / len(p[slot])] * len(p[slot])
    assert lab.compare("原话", tasks, p)["strict"] == 0


@pytest.mark.parametrize("bad", ([True, 0], [1], None, [float("nan"), 0], [1.01, -0.01], [0, 0]))
def test_invalid_probabilities(lab, tasks, bad):
    p = scores(lab.batch("原话", tasks), 1, 1, 1, 1, 0, 0)
    p[-1] = bad
    for values in (p, p[:-1], p + p):
        with pytest.raises(ValueError):
            lab.compare("原话", tasks, values)


def test_invalid_items_and_limits(lab, tasks):
    with pytest.raises(ValueError):
        lab.batch("<|bad|>", tasks)
    with pytest.raises(ValueError):
        lab.Task("<|bad|>", True, 10)
    for args in (
        (" ", True, 5),
        ("甲灯", 1, 5),
        ("灯", True, False),
        ("灯", False, 86401),
        ("灯", False, 1, ("灯",)),
    ):
        with pytest.raises(ValueError):
            lab.Task(*args)
    for text, items in (
        (" ", tasks),
        ("原话\n", tasks),
        ("原话", tasks * 2),
        ("原话", ()),
        ("原话", list(tasks)),
    ):
        with pytest.raises(ValueError):
            lab.batch(text, items)


@pytest.fixture
def fields(lab):
    import home_base_cancel_fields

    return home_base_cancel_fields


def test_field_questions_do_not_see_which_task_is_latest(fields, tasks):
    entries = tasks[:2]
    rows = fields.batch("原话", entries)
    assert len(rows) == 5 and rows == fields.batch("原话", entries[::-1])
    assert all(row["state"] == {"用户原话": "原话"} for row in rows)
    p = scores(rows, "cancel", "latest", 0, "none", 0)
    for order in (entries, entries[::-1]):
        assert fields.compare("原话", order, p)["proposal"] == 2
    reversed_name = rows[2]["question"]["options"].index("乙灯")
    p = scores(rows, "cancel", "none", reversed_name, "off", 5)
    assert fields.compare("原话", entries, p)["proposal"] == 2
    assert fields.compare("原话", entries[::-1], p)["proposal"] == 1


def test_field_intersection_does_not_guess_or_discard_constraints(fields, tasks):
    rows = fields.batch("原话", tasks)
    name = rows[2]["question"]["options"].index("甲灯")
    for order, target, power, seconds in (
        ("none", name, "on", 15),
        ("first", name, "off", 0),
        ("first", name, "none", 5),
        ("none", 0, "none", 0),
        ("latest", -1, "none", 0),
        ("none", name, "none", -1),
        ("other", name, "on", 15),
        ("second", 0, "other", 0),
    ):
        p = scores(rows, "cancel", order, target, power, seconds)
        assert fields.compare("原话", tasks, p)["proposal"] == 0
    p = scores(rows, "cancel", "latest", name, "on", 15)
    assert fields.compare("原话", tasks, p)["proposal"] == 3
    for slot in range(5):
        uncertain = list(p)
        uncertain[slot] = [1 / len(p[slot])] * len(p[slot])
        assert fields.compare("原话", tasks, uncertain)["proposal"] == 0


def test_reject_noncommands_even_with_unique_match(fields, tasks):
    rows = fields.batch("原话", tasks)
    for intent in ("keep", "query", "edit", "other"):
        p = scores(rows, intent, "second", 0, "off", 5)
        result = fields.compare("原话", tasks, p)
        assert result["match"] == 2 and result["proposal"] == 0
        with pytest.raises(ValueError):
            fields.compare("原话", tasks, p[:-1])


def test_repeated_power_distinguished_only_by_delay(fields, lab):
    tasks = (lab.Task("甲灯", True, 10), lab.Task("甲灯", True, 60))
    rows = fields.batch("原话", tasks)
    for seconds, position in ((0, 0), (10, 1), (60, 2)):
        p = scores(rows, "cancel", "none", 1, "on", seconds)
        assert fields.compare("原话", tasks, p)["proposal"] == position
    assert fields.compare("原话", tasks, scores(rows, "cancel", "third", 0, "none", 0))["proposal"] == 0


def test_metrics_separate_mistarget_from_unwanted_cancellation(lab, fields, tasks):
    from home_base_cancel_audit import audit
    from home_base_prepare import encoded, sha

    def sample(text, expected):
        left = lab.batch(text, tasks)
        right = fields.batch(text, tasks)
        a = [sha(encoded(left)), scores(left, 1, 2, 2, 0, 1, 0), 70]
        b = [sha(encoded(right)), scores(right, "cancel", "first", 0, "none", 0), 50]
        return (text, tasks, expected, a, b)

    records = [sample("甲", 2), sample("乙", 0)]
    result = audit(records)
    assert result["methods"]["strict"]["correct"] == 1
    assert result["methods"]["fields"]["wrong_target"] == 1
    assert result["methods"]["fields"]["spurious"] == 1
    assert result["methods"]["consensus"]["missed"] == 1
    assert result["methods"]["consensus"]["untouched"] == 1
    assert result["fields_latency"]["median_ms"] == 50
    for wrong in (records * 2, records[:1], [*records, sample("丙", True)]):
        with pytest.raises(ValueError):
            audit(wrong)
    records[1][-1][0] = records[0][-1][0]
    with pytest.raises(ValueError):
        audit(records)


@pytest.fixture
def reference(lab):
    import home_base_cancel_reference as ref

    from ldm import home_base as home

    room = home.Room("测试房", tuple(home.Device(n, "lamp") for n in ("甲灯", "乙灯", "灯带1", "灯带10")))

    def replay(text, tasks, order="none", reference="name", power="none", timing="now", intent="cancel"):
        p = scores(ref.batch(text, tasks), intent, order, reference, power, timing)
        return ref.compare(text, tasks, p, room)["proposal"]

    return replay


def test_rank_cannot_override_names_or_other_constraints(reference, tasks):
    assert reference("原话", tasks, "latest", "latest") == 3
    assert reference("原话", tasks, "first", "latest") == 0
    assert reference("原话", tasks, "latest", "latest", "off") == 0
    assert reference("甲灯", tasks, "latest", "latest") == 0
    assert reference("甲灯和乙灯", tasks) == 0
    assert reference("原话", tasks, reference="single") == 0
    assert reference("原话", tasks[:1], reference="single") == 1
    assert reference("乙灯", tasks, intent="keep") == 0
    assert reference("乙灯", tasks, timing="later") == 0


def test_name_cannot_choose_another_lamp(reference, tasks, lab):
    assert reference("乙灯", tasks) == 2
    assert reference("乙灯", tasks, power="on") == 0
    assert reference("甲灯", tasks, power="on") == 0
    assert reference("丙灯", tasks[:1]) == 0
    assert reference("灯带10", (lab.Task("灯带1", True, 12),)) == 0
    assert reference("灯带1", (lab.Task("灯带1", True, 12),)) == 1
    with pytest.raises(ValueError):
        reference("丙灯", (lab.Task("丙灯", True, 12),))


def test_time_is_a_constraint_not_a_replacement_for_the_name(reference, lab):
    tasks = (lab.Task("甲灯", True, 30), lab.Task("甲灯", True, 60), lab.Task("乙灯", True, 15))
    assert reference("甲灯", tasks) == 0
    assert reference("甲灯30秒", tasks) == 1
    assert reference("一分钟 甲灯", tasks) == 2
    assert reference("乙灯30秒", tasks) == 0
    assert reference("乙灯30秒或15秒", tasks) == 0
    assert reference("乙灯几秒", tasks) == 0


def test_counterfactual_rebinds_only_identical_model_inputs(lab, tasks):
    import home_base_cancel_reference as ref
    from home_base_prepare import encoded, sha

    from ldm import home_base as home

    room = home.Room("测试房", (home.Device("甲灯", "lamp"), home.Device("乙灯", "lamp")))
    batch = ref.batch("乙灯", tasks)
    evidence = dict(
        question_digest=sha(encoded(batch)),
        probabilities=scores(batch, "cancel", "none", "name", "off", "now"),
    )
    assert ref.replay("乙灯", tasks, room, **evidence)["proposal"] == 2
    assert ref.replay("乙灯", tasks[1:], room, **evidence)["proposal"] == 1
    assert ref.replay("乙灯", tasks[:1], room, **evidence)["proposal"] == 0
    with pytest.raises(ValueError):
        ref.replay("甲灯", tasks, room, **evidence)
