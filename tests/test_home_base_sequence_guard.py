"""The order veto may only withhold a proposed one-step decision."""

import home_base_sequence_guard as guard
import pytest

seq = guard.seq
room = seq.home.Room("测试间", (seq.home.Device("灯甲", "lamp"), seq.home.Device("灯乙", "lamp")))
text = "灯乙先开再关，灯甲保持原样"
one = seq.Draft("single", "灯乙", "灯甲", ("off",))
other = seq.Draft("other")
two = seq.Draft("ordered", "灯乙", "灯甲", ("on", "off"))


def pair(left, right):
    return seq.Comparison(left, right, left if left == right else None)


@pytest.mark.parametrize(
    "contrary",
    [
        two,
        seq.Draft("withdrawn"),
        seq.Draft("uncertain"),
        seq.Draft("single", "灯乙", "灯甲", ("on",)),
        seq.Draft("single", "灯甲", "灯乙", ("off",)),
    ],
)
@pytest.mark.parametrize("reverse", [True, False])
def test_one_contrary_view_suffices(contrary, reverse):
    readings = [one, contrary]
    if reverse:
        readings.reverse()
    previous = pair(*readings)
    candidate = pair(one, one)
    assert previous.agreed is None
    result = guard.veto(room, text, candidate, previous)
    assert result.agreed == seq.Draft("uncertain")
    assert candidate == pair(one, one)


@pytest.mark.parametrize("prior", [pair(one, one), pair(one, other), pair(other, other)])
def test_no_conflicting_order_or_step(prior):
    proposal = pair(one, one)
    assert guard.veto(room, text, proposal, prior) is proposal


@pytest.mark.parametrize("candidate", [pair(two, two), pair(one, other), pair(other, other), pair(two, one)])
def test_cannot_turn_a_rejection_into_an_action(candidate):
    assert guard.veto(room, text, candidate, pair(one, one)) is candidate


@pytest.mark.parametrize(
    "bad",
    [
        seq.Comparison(one, two, one),
        seq.Comparison(one, one, None),
        None,
        pair(seq.Draft("single", "灯丙", "灯甲", ("on",)), one),
    ],
)
def test_invalid_result_on_either_side_fails(bad):
    with pytest.raises(ValueError):
        guard.veto(room, text, bad, pair(one, one))
    with pytest.raises(ValueError):
        guard.veto(room, text, pair(other, other), bad)
