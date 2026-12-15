from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_contact_sequence_cases

    return home_contact_sequence_cases


def test_contact_pairs_cover_both_directions_and_do_not_depend_on_specific_labels(suite):
    for label, channel in (("客房面板", 1), ("窗边继电器", 2)):
        rows = list(suite.cases(label, channel))
        assert len(rows) == len({text for *_, text in rows}) == 16
        assert all(f"{label}第{channel}路" in text for *_, text in rows)
        assert Counter((before, single) for _, before, single, _ in rows) == {
            (before, single): 4 for before in (False, True) for single in (False, True)
        }
        extra = list(suite.additional_cases(label, channel))
        assert len(extra) == 8 and sum(needed for _, _, needed, _ in extra) == 2
        assert len({text for *_, text in rows + extra}) == 24


@pytest.mark.parametrize("initial", [True, False])
def test_partial_action_can_never_pass_sequence_check(suite, initial):
    target = dict(label="A", channel=1, initial=initial)
    contact = {"before": initial, "goal": not initial, "channel": 1}
    first = dict(action="open_contact" if initial else "close_contact", target="A", executed=False,
                 room_contact=contact)
    assert suite.accepts(first, **target, single=True)
    assert not suite.accepts(first, **target, single=False)
    clarified = dict(action="clarify", target=None, executed=False)
    assert suite.accepts(clarified, **target, single=False)
    assert not suite.accepts(clarified, **target, single=True)
    assert not suite.accepts(dict(clarified, room_contact=contact), **target, single=False)
    for update in (dict(target="B"), dict(executed=True), dict(room_contact=None),
                   dict(room_contact=dict(contact, channel=True)), dict(room_contact=dict(contact, channel=2)),
                   dict(room_contact=dict(contact, before=not initial)), dict(room_contact=dict(contact, goal=initial))):
        assert not suite.accepts({**first, **update}, **target, single=True)
