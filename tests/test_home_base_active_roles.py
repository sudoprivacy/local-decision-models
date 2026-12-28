"""Bounded offline role comparisons and first-mention invariants."""

from pathlib import Path

import pytest
import torch

from ldm import home_base as h

ROOM = h.Room("示例", (h.Device("顶灯10", "lamp"), h.Device("顶灯1", "lamp"), h.Device("布帘", "curtain")))
TEXT = "打开顶灯1，关顶灯10，前一件不用了。"


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_role_audit

    return home_base_role_audit


def test_inputs_follow_mentions_not_catalog_or_numeric_labels(m):
    s = m.roles
    txt = TEXT + "先别动顶灯1。"
    row = s.encode(ROOM, txt)
    assert row == s.encode(h.Room("示例", tuple(reversed(ROOM.devices))), txt)
    assert row.first < row.second
    assert row.sequence.symbols[row.first] == row.sequence.symbols[-2]
    assert row.sequence.symbols[row.first] != row.sequence.symbols[row.second]
    assert row == s.encode(ROOM, txt)
    assert "顶灯" not in repr(row)
    for fragment in ("打开顶灯10", "顶灯1，顶灯1", "打开顶灯1、顶灯10和布帘", "全关"):
        with pytest.raises(ValueError, match="two_named"):
            s.encode(ROOM, fragment)


def test_padding_and_batch_order_do_not_change_scores(m):
    s = m.roles
    rows = [s.encode(ROOM, t) for t in (TEXT, "布帘和顶灯10", "开顶灯10，顶灯1保持")]
    model = s.RoleHead(s.spans.vocabulary([x.sequence for x in rows]))
    with pytest.raises(ValueError, match="evaluation_mode"):
        model.predict(rows)
    model.eval()
    batched = model.predict(rows)
    for r, p in zip(rows, batched, strict=True):
        assert p == pytest.approx(model.predict([r])[0], abs=1e-6)
        assert len(p) == 4 and sum(p) == pytest.approx(1)
    with torch.no_grad():
        model.choice[-1].bias[1] = float("nan")
    with pytest.raises(ValueError, match="invalid_role_scores"):
        model.predict(rows)


def test_numeric_roles_are_distinct_without_rebinding_devices(m):
    import home_base_role_numbers as numbers

    def text(n):
        return f"关顶灯10，开顶灯1，撤销第{n}项"

    old = m.roles.encode(ROOM, text("1"))
    assert old == m.roles.encode(ROOM, text("2"))
    first = numbers.encode(ROOM, text("1"))
    second = numbers.encode(ROOM, text("2"))
    assert first != second
    assert first == numbers.encode(ROOM, text("１")) == numbers.encode(ROOM, text("一"))
    assert second == numbers.encode(ROOM, text("２")) == numbers.encode(ROOM, text("二"))
    assert old.sequence.offsets == first.sequence.offsets == second.sequence.offsets
    for i, name in ((first.first, "顶灯10"), (first.second, "顶灯1")):
        lo, hi = first.sequence.offsets[i]
        assert text("1")[lo:hi] == name
        assert first.sequence.symbols[i] == old.sequence.symbols[i]
    model = m.roles.RoleHead(("一", "二")).eval()
    assert len(numbers.predict(model, [first, second])) == 2
    with pytest.raises(ValueError, match="unrepresented_numeric_role"):
        numbers.predict(m.roles.RoleHead(("一",)).eval(), [first, second])


def test_multidigit_values_are_not_rewritten_or_reinterpreted(m):
    import home_base_role_numbers as numbers

    text = "把顶灯1调到４０%，顶灯10保持"
    row = numbers.encode(ROOM, text)
    i = row.sequence.offsets.index((text.index("４"), text.index("４") + 1))
    assert row.sequence.symbols[i : i + 2] == ("四", "零")
    assert "".join(text[lo:hi] for lo, hi in row.sequence.offsets) == text


@pytest.mark.parametrize(
    "bad", [(1, 0, 0), (0, 0, 0, True), (float("nan"), 0, 0, 0), (0.9, 0.3, 0, 0), (-0.1, 0.6, 0.1, 0.4)]
)
def test_invalid_role_scores(m, bad):
    with pytest.raises(ValueError):
        m.roles.choice(bad)


def test_uncertain_and_invalid_training(m):
    s = m.roles
    assert s.choice((0, 0.9, 0.1, 0)) is None
    assert s.choice((0, 0.91, 0.09, 0)) == s.FIRST_ONLY
    assert s.choice((0.4, 0.2, 0.4, 0)) is None
    args = dict(steps=1, size=1, seconds=1, seed=0)
    row = s.encode(ROOM, TEXT)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with pytest.raises(ValueError, match="supervision"):
            s.fit([(row, x) for x in (0, True, 2, 3)], **args)
        with pytest.raises(ValueError, match="supervision"):
            s.fit([(row, x) for x in (0, 1, 2, 2)], **args)
        with pytest.raises(ValueError, match="limits"):
            s.fit([(row, x) for x in range(4)], **(args | dict(steps=1201)))
    finally:
        torch.set_num_threads(old)


def response(m, labels, text=TEXT):
    from home_base_score import score_batch

    rows = m.turn.questions(ROOM, text)
    p = [[int(y == z) for z in r["codes"]] for r, y in zip(rows, labels, strict=True)]
    return score_batch(rows, lambda _: (p, 12), turn_review=True)


class Role:
    def __init__(self, active):
        self.active = active

    def predict(self, rows):
        assert len(rows) == 1
        return [tuple(int(k == self.active) for k in range(4))]


@pytest.mark.parametrize(
    ("role", "steps", "preserve"),
    [(1, (("顶灯1", "on"),), ("顶灯10",)), (2, (("顶灯10", "off"),), ("顶灯1",))],
)
def test_retained_operation_must_have_won_for_that_target(m, role, steps, preserve):
    ans = response(m, ("one", "on", "off", "named_now"))
    before, after, v = m.compare_single_intent(ROOM, TEXT, ans, Role(role))
    assert v == role and before == h.Decision("stop") and after == h.Decision("write", steps, preserve)
    with pytest.raises(ValueError, match="mismatch"):
        m.compare(ROOM, TEXT + "啊", ans, Role(role))


@pytest.mark.parametrize(
    "labels",
    [
        ("pair", "on", "off", "named_now"),
        ("one", "on", "preserve", "named_now"),
        ("stop", "stop", "stop", "hold"),
        ("mentor", "on", "off", "defer"),
        ("one", "on", "off", "hold"),
        ("read", "status", "status", "observe"),
    ],
)
def test_prior_result_and_review_veto_survive(m, labels):
    before, after, role = m.compare(ROOM, TEXT, response(m, labels), None)
    assert before == after and role is None


@pytest.mark.parametrize(
    "labels",
    [
        ("mentor", "on", "off", "named_now"),
        ("stop", "on", "off", "named_now"),
        ("pair", "on", "preserve", "named_now"),
        ("one", "on", "stop", "named_now"),
        ("one", "on", "status", "named_now"),
    ],
)
def test_route_or_action_conflict_stays_unresolved_in_narrow_comparison(m, labels):
    ans = response(m, labels)
    old, hypothesis, _ = m.compare(ROOM, TEXT, ans, Role(1))
    assert old == h.Decision("stop") and hypothesis.route == "write"
    assert m.compare_single_intent(ROOM, TEXT, ans, Role(1))[:2] == (old, old)


@pytest.mark.parametrize("op", ["stop", "status", "preserve"])
def test_unavailable_retained_action_is_never_guessed(m, op):
    ans = response(m, ("stop", "on", op, "named_now"))
    assert m.compare(ROOM, TEXT, ans, Role(2))[:2] == (h.Decision("stop"),) * 2


@pytest.mark.parametrize("role", [0, 3])
def test_neither_and_both_do_not_supply_a_missing_single_action(m, role):
    ans = response(m, ("one", "on", "off", "named_now"))
    old, new, _ = m.compare(ROOM, TEXT, ans, Role(role))
    assert old == new == h.Decision("stop")
