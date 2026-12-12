import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from home_contact_menu import choose_contact_menu, contact_menu
from prepare_home_contact_menu import samples


def test_menu_uses_observed_boolean_state_for_each_registered_output():
    raw, rows, wanted = next(samples(held=True))
    state, _, options = contact_menu(raw, rows)
    assert state["员工原话"] == raw and wanted in options
    assert len(options) == 13
    offline = copy.deepcopy(rows)
    for row in offline:
        row["online"] = False
    assert set(contact_menu(raw, offline)[2]) == {"unchanged", "other", "clarify"}
    with pytest.raises(ValueError, match="Incomplete"):
        contact_menu(raw, rows + [rows[0]])


def test_agreeing_votes_map_to_observed_command_and_disagreement_emits_no_address():
    raw, rows, wanted = next(samples(held=True))
    def score(questions, role):
        assert role == "contact"
        left, right = questions
        assert left[:2] == right[:2] and left[0]["员工原话"] == raw
        assert list(left[2]) == list(reversed(right[2]))
        return iter((wanted, vote)), 23
    vote = wanted
    decision = choose_contact_menu(raw, rows, score)
    assert decision["room_contact"] == {"before": not wanted[2], "goal": wanted[2], "channel": wanted[1]}
    assert decision["target"] == wanted[0] and decision["inference_ms"] == 23
    vote = "unchanged"
    assert choose_contact_menu(raw, rows, score) == {"target": "clarify", "action": "clarify", "inference_ms": 23}


def test_channel_pairs_have_identical_room_state_and_noop_counterparts():
    frozen = list(samples(held=True))
    assert len(frozen) == 64
    assert not {r[0] for r in frozen}.intersection(r[0] for r in samples())
    for i in range(0, len(frozen), 8):
        one, two = frozen[i], frozen[i + 2]
        assert one[1] == two[1] and one[2][1] == 1 and two[2][1] == 2
        for j in (i, i + 2):
            raw, before, action = frozen[j]
            again, after, answer = frozen[j + 1]
            assert raw == again and answer == "unchanged"
            assert action in contact_menu(raw, before)[2] and action not in contact_menu(raw, after)[2]


def test_an_unrepresentable_room_never_offers_a_partial_list_of_outputs():
    raw, rows, _ = next(samples(held=True))
    oversized = [dict(rows[0], label=f"测试器{i}", state={"channel_power": {"1": True, "2": False}})
                 for i in range(8)]
    for devices in ([], oversized):
        assert choose_contact_menu(raw, devices, None) == {"target": "clarify", "action": "clarify", "inference_ms": 0}
