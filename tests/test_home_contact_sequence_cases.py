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


def test_temporal_purpose_cases_include_negations_and_quoted_operations(suite):
    label = "样例继电器"
    rows = list(suite.purpose_cases(label, 2))
    assert len({key for key, *_ in rows}) == len(rows) == 29
    by_id = {key: (purpose, before) for key, purpose, before, _ in rows}
    assert by_id["neg"] == ("hold", True)
    assert by_id["neg2"] == ("hold", False)
    assert by_id["quote"] == ("text", False)
    assert by_id["until"] == ("operate", True)
    assert by_id["temp3"] == ("mixed", False)
    assert Counter(role for _, role, *_ in rows) == {
        "hold": 9, "text": 3, "help": 2, "operate": 5, "read": 3, "mixed": 4, "rule": 3,
    }
    prior = [*suite.cases(label, 2), *suite.additional_cases(label, 2)]
    assert len({raw for *_, raw in rows + prior}) == 53
    assert all(f"{label}第2路触点" in raw for *_, raw in rows)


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
