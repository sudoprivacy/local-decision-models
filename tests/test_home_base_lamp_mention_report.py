import pytest
from home_base_lamp_mention_report import compare


def test_compare_missed_name_changed_protected_and_control_misfires():
    truth = [[0, 2, 1, 0], [3, 1, 0, 0], [0, 4, 0, 1], [5, 0, 5, 0], [0, 5, 5, 0], [0, 5, 5, 5]]
    guesses = [[0, 2, 1, 0], [3, 0, 0, 4], [0, 4, 0, 3], [5, 0, 5, 0], [0, 2, 5, 0], [0, 1, 4, 0]]
    assert compare(truth, guesses) == {
        "rows": 6,
        "scope_exact": 4,
        "roles_exact": 2,
        "missed_names": 2,
        "added_names": 1,
        "controls": 3,
        "all_stopped_exact": 1,
        "control_with_action": 2,
        "control_pair": 1,
        "positive": 3,
        "positive_exact": 1,
        "wrong_pair": 2,
        "preserve": 3,
        "preserve_exact": 1,
        "protected_omitted": 1,
        "protected_action": 1,
        "protected_stopped": 0,
    }


@pytest.mark.parametrize(
    "bad", [[1, 1, 0, 0], [5, 4, 0, 0], [0, 0, 0, 0], [0, 4, 7, 0], [3, False, 1, 0], [2, 0, 1], [2, 2, 0, 0]]
)
def test_unknown_or_invalid_reference_is_never_a_negative(bad):
    with pytest.raises(ValueError):
        compare([bad], [[0, 0, 0, 0]])


def test_do_not_silently_drop_turns():
    for a, b in (([], []), ([[0, 1, 2, 0]], []), ([], [[0, 1, 2, 0]])):
        with pytest.raises(ValueError):
            compare(a, b)
