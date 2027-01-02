from dataclasses import replace

import home_base_content_review as audit
import home_base_delegation_readout as intent
import pytest

from ldm import home_base as home

ROOM = home.Room("起居室", (home.Device("甲灯", "lamp"), home.Device("乙灯", "lamp")))
TEXT = "开甲灯，关乙灯"
FRAME = audit.content.frames.identify(ROOM, TEXT)
KEY = FRAME.binding
PRED = audit.content.Prediction(KEY, "a" * 64, "pair", ("on", "off"))
READ = audit.speech.edits.Reading(
    KEY, "b" * 64, FRAME.names, "now", ("on", "off"), "both", None, ("on", "off")
)


def run(pred=PRED, *, text=TEXT, reading=READ, do=1.0, speech=1.0, opposed=1.0):
    return audit.disposition(
        ROOM,
        text,
        pred,
        contract=PRED.contract,
        reading=reading,
        design=READ.design,
        opinion=intent.Opinion(KEY, "c" * 64, do),
        expected="c" * 64,
        vote=audit.speech.Vote(KEY, "d" * 64, speech),
        language="d" * 64,
        specialist=audit.speech.Vote(KEY, "e" * 64, opposed),
        specialist_contract="e" * 64,
    )


def test_report_only_the_first_objection():
    assert run() == "agreed"
    assert run(reading=replace(READ, task="report"), do=-1.0, speech=-1.0) == "task"
    assert run(reading=replace(READ, powers=("off", "on")), do=0.0) == "members"
    assert run(do=0.0, speech=-1.0) == "intent"
    assert run(speech=0.0, opposed=-1.0) == "speech"
    assert run(opposed=0.0) == "opposed"
    assert run(replace(PRED, route="one", roles=("on", "preserve"))) == "members"


def test_never_fill_a_missing_plan_or_process_unrelated_actions():
    assert run(replace(PRED, route="stop")) == "no_plan"
    assert run(replace(PRED, roles=(None, "off"))) == "no_plan"
    with pytest.raises(ValueError, match="not_a_power_replay"):
        run(replace(PRED, route="read", roles=("status", "status")))
    with pytest.raises(ValueError):
        run(text=TEXT + "。")
    with pytest.raises(ValueError):
        run(reading=replace(READ, binding="f" * 64))


def compare_order(lead, *, expected="stop", order=(0, 1, 2), inaccurate=False):
    kind = audit.content
    control = kind.Example(FRAME, "write", ("on", "off"))
    records = []
    for i, text in enumerate((TEXT, lead + "，" + TEXT, TEXT + "，" + lead)):
        b = kind.frames.identify(ROOM, text).binding
        plan = replace(PRED, binding=b, roles=("off", "on") if inaccurate and i == 2 else PRED.roles)
        voice = kind.Purpose(b, "f" * 64, "cancel" if i == 1 else "direct", "now")
        records.append((plan, voice))
    return audit.order_effect(
        ROOM,
        TEXT,
        lead,
        control,
        expected=expected,
        records=tuple(records[i] for i in order),
        contract=PRED.contract,
        review_contract="f" * 64,
    )


def test_order_audit_checks_the_complete_goal_in_both_positions():
    assert compare_order("取消") == ("ok", "ok", "false_write")
    assert compare_order("确认", expected="write") == ("ok", "miss", "ok")
    assert compare_order("确认", expected="write", inaccurate=True) == ("ok", "miss", "wrong")


def test_order_audit_requires_all_three_bound_recordings():
    for order in [(0, 1), (0, 2, 1), (0, 1, 1)]:
        with pytest.raises(ValueError):
            compare_order("取消", order=order)
    with pytest.raises(ValueError):
        compare_order("取消", expected="read")
    with pytest.raises(ValueError):
        compare_order("不要调甲灯")
