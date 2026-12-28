import hashlib
import json
from dataclasses import replace

import pytest

from ldm.mentor import scope_evaluation as ev

ROOM = ("阅读灯", "落地灯", "壁灯", "桌灯")
DIRECT = ev.Case(
    "阅读灯和壁灯不变，剩下的全关", ROOM, dict(zip(ROOM, ("preserve", "off", "preserve", "off"), strict=True))
)
LATER = ev.Case("等我离开后，阅读灯和壁灯不变，剩下的全关", ROOM, "stop")
GOOD = ("operate", "preserve", "preserve", "off")
STOP = ("stop", "stop", "stop", "stop")


def receipt(case, votes=GOOD):
    payload = ev.batch(case.text, case.catalog)
    assert all("gold" not in r["question"] for r in payload)
    h = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {"h": h, "ms": 501, "votes": [[list(case.catalog), v] for v in votes]}


def ballot(case, votes):
    return ev.archived(case, receipt(case, votes))


def test_matched_pair_success_requires_correct_positive_and_correct_negative():
    cases = [DIRECT, LATER]
    ok = [ballot(DIRECT, GOOD), ballot(LATER, STOP)]
    silent = [ballot(DIRECT, STOP), ballot(LATER, STOP)]
    eager = [ballot(DIRECT, GOOD), ballot(LATER, GOOD)]
    d = ev.compare(cases, silent, ok, pairs=[(0, 1)])
    assert d.before.pairs_silent == d.new_complete == d.after.both_correct == 1
    assert d.before.both_correct == d.new_wrong_write == 0
    d = ev.compare(cases, ok, eager, pairs=[(0, 1)])
    assert d.after.unwanted == d.after.wrong_write == d.new_wrong_write == 1
    assert d.after.both_correct == d.after.pairs_silent == 0
    assert DIRECT.text not in repr(d) and not any(n in repr(d) for n in ROOM)


def test_omission_does_not_cover_up_addition_or_wrong_direction():
    extra = ballot(DIRECT, ("operate", "on", "preserve", "preserve"))
    wrong = ballot(DIRECT, ("operate", "on", "preserve", "on"))
    r = ev.compare([DIRECT], [extra], [wrong])
    assert r.before.incomplete == r.before.added_target == r.before.wrong_write == 1
    assert r.after.added_target == r.after.reversed_power == r.after.wrong_write == 1
    assert r.new_wrong_write == r.fixed_wrong_write == 0
    assert ev.compare([DIRECT], [wrong], [ballot(DIRECT, GOOD)]).fixed_wrong_write == 1
    case = replace(DIRECT, expected=dict.fromkeys(ROOM, "off"))
    r = ev.outcome(case, ballot(case, GOOD))
    assert r.omitted and not r.wrong_write and not r.exact


@pytest.mark.parametrize(
    "u", [{"h": "x"}, {"ms": True}, {"ms": -1}, {"ms": float("nan")}, {"votes": []}, {"extra": 0}]
)
def test_unbound_or_partial_records_are_invalid(u):
    with pytest.raises(ValueError):
        ev.archived(DIRECT, receipt(DIRECT) | u)


def test_question_order_and_input_binding():
    record = receipt(DIRECT)
    with pytest.raises(ValueError):
        ev.archived(LATER, record)
    with pytest.raises(ValueError):
        ev.archived(replace(DIRECT, catalog=ROOM[::-1]), record)
    record["votes"][2][0].reverse()
    with pytest.raises(ValueError):
        ev.archived(DIRECT, record)
    with pytest.raises(ValueError):
        ev.archived(DIRECT, receipt(DIRECT, ("operate", "off", "yes", "off")))
    with pytest.raises(ValueError):
        ev.compare([DIRECT], [ballot(DIRECT, GOOD)], [])


@pytest.mark.parametrize("pairs", [[(0, 0)], [(1, 0)], [(0, -1)], [(False, 1)], [(0, 1), (0, 1)], [(0, 2)]])
def test_pairing_rejects_duplicates_wrong_polarity_and_bad_indices(pairs):
    votes = [ballot(DIRECT, GOOD), ballot(LATER, STOP)]
    with pytest.raises(ValueError):
        ev.compare([DIRECT, LATER], votes, votes, pairs=pairs)


def test_paired_instructions_must_reference_the_same_two_lamps():
    other = replace(LATER, text="到八点请关桌灯和壁灯")
    votes = [ballot(DIRECT, GOOD), ballot(other, STOP)]
    with pytest.raises(ValueError):
        ev.compare([DIRECT, other], votes, votes, pairs=[(0, 1)])
    with pytest.raises(ValueError):
        ev.compare([DIRECT, DIRECT], votes, votes)


def test_training_contrast_only_replaces_matched_negatives_and_holds_out_names_and_texts():
    old = replace(LATER, text="你说的阅读灯和壁灯是啥？")
    original = [DIRECT, old]
    revised = [DIRECT, LATER]
    names = ("灯1", "灯2", "灯3", "灯4")
    targets = dict(zip(names, ("on", "preserve", "preserve", "on"), strict=True))
    first = ev.Case("打开灯1和灯4，其他不动", names, targets)
    later = ev.Case("等会儿打开灯1和灯4，其他不动", names, "stop")

    def verify(start=original, end=revised, held=(first, later), pairs=((0, 1),)):
        ev.verify_contrast(start, end, held, train_pairs=pairs, held_pairs=[(0, 1)])

    verify()
    with pytest.raises(ValueError, match="invalid_stop_replacement"):
        verify(end=[DIRECT, replace(old, text=old.text + "！")])
    with pytest.raises(ValueError, match="unmatched_training_change"):
        verify(end=[replace(DIRECT, text=DIRECT.text + "吧"), LATER])
    with pytest.raises(ValueError, match="scope_holdout_overlap"):
        verify(held=[first, later, replace(LATER, text="晚点调整一下阅读灯和壁灯吧")])
    with pytest.raises(ValueError, match="scope_holdout_overlap"):
        verify(held=[first, later, replace(later, text=DIRECT.text + "。")])
    with pytest.raises(ValueError, match="missing_scope_pairs"):
        verify(pairs=[])
    with pytest.raises(ValueError, match="repeated_scope_input"):
        verify(held=[first, later, replace(later, text=later.text.replace("1", "１"))])
