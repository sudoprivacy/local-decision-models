"""Synthetic vote tables. No device, model weights or network."""

import json
from pathlib import Path

import pytest

from ldm import home_base as h


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_delta as delta
    from home_base_scope_prompt_replay import probe

    room = h.Room("测试房", tuple(h.Device(n, "lamp") for n in ("细灯", "大灯", "高灯")))

    def member(text, goals, first, second):
        rows = delta.questions(room, text, arm=delta.ARM)

        def receipt(labels):
            vectors = [
                [float(code == label) for code in q["codes"]] for q, label in zip(rows, labels, strict=True)
            ]
            return probe(room, text, delta.ARM, lambda _: (vectors, 3))

        return text, goals, receipt(first), receipt(second)

    return delta.compare, room, member


BOTH = ("pair", "brightness:47", "on", "named_now")
ONE = ("one", "brightness:47", "preserve", "named_now")
STOP = ("stop", "stop", "stop", "hold")
GOALS = {"细灯": "brightness:47", "大灯": "on"}


def test_equal_total_does_not_hide_lost_action(audit):
    compare, room, member = audit
    full = member("细灯亮度调到47%，大灯打开", GOALS, BOTH, ONE)
    contrast = member("细灯亮度调到47%，大灯开着呢", {"细灯": "brightness:47"}, BOTH, ONE)
    stats = compare([(room, full, contrast)])
    assert stats["members"]["prior_matched"] == stats["members"]["candidate_matched"] == 1
    assert stats["members"]["regressed"] == stats["members"]["fixed"] == 1
    assert stats["members"]["new_write_errors"] == stats["members"]["removed_write_errors"] == 1
    assert stats["by_goal_count"][2]["candidate_partial_write"] == 1
    assert stats["by_goal_count"][1]["prior_wrong_plan"] == 1
    assert stats["pairs"]["candidate"] == 0
    assert "细灯" not in json.dumps(stats, ensure_ascii=False)


def test_deferred_is_graded_only_for_immediate_operations(audit):
    compare, room, member = audit
    full = member("细灯调到47%，大灯打开", GOALS, BOTH, BOTH)
    contrast = member("明早细灯调到47%，大灯打开", {}, STOP, BOTH)
    stats = compare([(room, full, contrast)])
    assert stats["pairs"] == dict(n=1, prior=1, candidate=0, lost=1, gained=0)
    assert stats["by_goal_count"][0]["candidate_unexpected_write"] == 1


def test_opposite_mention_order_and_trace_identity(audit):
    compare, room, member = audit
    full = member("细灯调到47%，大灯打开", GOALS, BOTH, BOTH)
    reverse = ("one", "preserve", "brightness:47", "named_now")
    other = member("大灯保持，细灯调到47%", {"细灯": "brightness:47"}, STOP, reverse)
    assert compare([(room, full, other)])["pairs"]["gained"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        compare([(room, full, other)] * 2)
    with pytest.raises(ValueError, match="inconsistent"):
        compare([(room, full, (*other[:3], full[3]))])


def test_reject_unrelated_control_or_invalid_goals(audit):
    compare, room, member = audit
    full = member("细灯调到47%，大灯打开", GOALS, BOTH, BOTH)
    other = member("细灯调到47%，大灯先不动", {"细灯": "brightness:88"}, ONE, ONE)
    with pytest.raises(ValueError, match="invalid_pair_goals"):
        compare([(room, full, other)])
    for goals in (GOALS, {"大灯": "off"}):
        with pytest.raises(ValueError, match="not_a_paired_contrast"):
            compare([(room, full, (other[0], goals, *other[2:]))])
    with pytest.raises(ValueError, match="empty"):
        compare([])
