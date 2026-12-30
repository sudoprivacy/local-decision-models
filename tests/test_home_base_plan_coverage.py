"""Synthetic room comparisons, no external model or hardware."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from ldm.home_base import Decision
from ldm.home_base_yeelight import _step


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_plan_coverage

    return home_base_plan_coverage


STOP = Decision("stop")
DEFER = Decision("mentor")
WRITE = Decision("write", (("白灯", "off"),))
KEEP = Decision("write", (("白灯", "off"),), ("蓝灯",))
PAIR = Decision("write", (("蓝灯", "off"), ("白灯", "off")))
READ = Decision("read", (("纸帘", "status"),))


def row(m, goal, earlier, later, text="关白灯和蓝灯", metric="intent"):
    data = dict(
        room="私有小屋",
        registered_rooms=["私有小屋"],
        snapshot=dict(
            devices=[
                dict(product_type=k, label=n, state={}) for k, n in ((3, "白灯"), (3, "蓝灯"), (6, "纸帘"))
            ]
        ),
        text=text,
    )

    def wrap(choice):
        return dict(
            trial=m.PREVIEW_VERSION,
            record=m.sha(m.encoded(data)),
            explicit_preserve=list(choice.preserve),
            withdrawn=[],
            plan=dict(
                mode="advice",
                executed=False,
                schema=m.turn.VERSION,
                request_binding=m.turn.binding(m._input(data), text),
                route=choice.route,
                steps=[_step(n, op) for n, op in choice.steps],
                preserve=list(choice.preserve),
                inference_ms=10,
            ),
        )

    return m.Sample(data, goal, wrap(earlier), wrap(later), metric)


def test_exact_per_request_unmeasured_families_and_private_counts(m):
    inv = Decision("inventory")
    both = row(m, PAIR, WRITE, Decision("write", PAIR.steps[::-1]))
    repeat = deepcopy(both)
    repeat.candidate["plan"]["inference_ms"] = 12
    repeat.record["snapshot"]["observed_at"] = "later"
    for side in (repeat.reference, repeat.candidate):
        side["record"] = m.sha(m.encoded(repeat.record))
    result = m.audit(
        [
            both,
            repeat,
            row(m, READ, READ, DEFER, "纸帘在哪里"),
            row(m, inv, inv, inv, "有什么设备"),
            row(m, STOP, STOP, STOP, "不用动了"),
            row(m, DEFER, DEFER, DEFER, "过十分钟再说"),
        ]
    )
    assert result["unique"] == 5 and result["repeated"] == 1
    assert result["candidate"]["local"]["requests"] == 3
    assert result["candidate"]["local"]["exact"] == 2
    assert result["candidate"]["all"]["exact"] == 4
    assert result["paired"]["regressed"] == result["paired"]["fixed"] == 1
    assert result["candidate"]["lamp/off"]["requests"] == 1
    assert result["reference"]["lamp/off"]["wrong_action"] == 1
    assert "lamp/kelvin" in result["missing"] and "curtain/status" not in result["missing"]
    assert all(x not in str(result) for x in ("纸帘", "小屋", "白灯", both.candidate["record"]))


def test_annotation_mismatch_is_distinct_from_wrong_action(m):
    item = row(m, WRITE, KEEP, KEEP, "关白灯，蓝灯那条撤回")
    item.candidate.update(explicit_preserve=[], withdrawn=["蓝灯"])
    result = m.audit([item])
    assert result["reference"]["write"]["protection_only"] == 1
    assert result["reference"]["write"]["wrong_action"] == 0
    assert result["candidate"]["write"]["exact"] == 1
    assert m.audit([replace(item, metric="plan", expected=KEEP)])["paired"]["fixed"] == 0


def test_wrong_action_changes_are_visible_even_between_two_errors(m):
    item = row(m, DEFER, PAIR, KEEP)
    result = m.audit([item])
    assert result["paired"]["persistent_write_errors"] == 1
    assert result["paired"]["new_or_changed_wrong_action"] == 1
    assert result["candidate"]["mentor"]["wrong_action"] == 1
    assert "local" not in result["candidate"]


def test_constraints_cannot_inflate_full_success(m):
    blocked = row(m, None, STOP, WRITE, "怎么关白灯", "no_write")
    no_power = row(m, None, WRITE, STOP, "晚点关白灯", "no_power")
    result = m.audit([row(m, PAIR, STOP, STOP), blocked, no_power])
    assert result["constraints"]["no_write"]["new_write_errors"] == 1
    assert result["constraints"]["no_power"]["fixed"] == 1
    assert result["paired"]["n"] == 1
    assert result["candidate"]["all"]["exact"] == 0
    with pytest.raises(ValueError, match="missing_full_plan"):
        m.audit([blocked, no_power])
    with pytest.raises(ValueError, match="separate_constraint"):
        m.audit([replace(blocked, expected=STOP)])


@pytest.mark.parametrize("attribute", ["goal", "receipt"])
def test_conflicting_repeat_rejected(m, attribute):
    first = row(m, PAIR, PAIR, PAIR)
    second = row(m, KEEP, PAIR, PAIR) if attribute == "goal" else row(m, PAIR, PAIR, STOP)
    with pytest.raises(ValueError, match="conflicting_repeat"):
        m.audit([first, second])


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("record", "wrong", "receipt"),
        ("trial", "wrong", "receipt"),
        ("request_binding", "stale", "receipt"),
        ("schema", "wrong", "receipt"),
        ("executed", True, "offline_advice"),
        ("mode", "live", "offline_advice"),
        ("route", "read", "operation"),
        ("route", "mentor", "route"),
        ("withdrawn", ["白灯"], "protection"),
        ("abstained", "unsure", "receipt"),
    ],
)
def test_unbound_or_contradictory_advice_rejected(m, field, value, error):
    item = row(m, WRITE, WRITE, WRITE)
    obj = item.candidate if field in item.candidate else item.candidate["plan"]
    obj[field] = value
    with pytest.raises(ValueError, match=error):
        m.audit([item])


@pytest.mark.parametrize(
    "bad",
    [
        Decision("write", (("不存在", "on"),)),
        Decision("write", (("白灯", "off"), ("白灯", "on"))),
        Decision("write", (("白灯", "off"),), ("白灯",)),
        Decision("write", (("纸帘", "on"),)),
        Decision("write", (("白灯", "brightness:77"),)),
        Decision("write", (("蓝灯", "preserve"),)),
        Decision("read", (("蓝灯", "on"),)),
        Decision("write"),
    ],
)
def test_invalid_targets_or_capabilities_never_enter_denominator(m, bad):
    with pytest.raises(ValueError, match="inconsistent"):
        m.audit([row(m, bad, STOP, STOP)])
