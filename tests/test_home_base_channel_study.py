"""Counterfactual attribution on invented devices only."""

from pathlib import Path

import pytest

from ldm import home_base as h
from ldm.home_base_scope import target_conflict

ROOM = h.Room(
    "画室", (h.Device("画灯", "lamp"), h.Device("双键", "panel", (1, 2)), h.Device("电盒", "relay", (1, 2)))
)
NAMES = ("画室", "餐厅")
LEVEL = h.Decision("write", (("画灯", "brightness:45"),), ("电盒",))
CONTACT = h.Decision("write", (("双键", "close:2"),), ("电盒",))


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_channel_study

    return home_base_channel_study


@pytest.mark.parametrize(
    "text,decision,kind",
    [
        ("电盒第1路保持，画灯调到45%", LEVEL, "named_channel"),
        ("画灯改成45%，电盒的第二路不动", LEVEL, "named_channel"),
        ("电盒别动，双键的第二路接通", CONTACT, "whole_endpoint"),
        ("电盒别动，麻烦接通双键第二路", CONTACT, "whole_endpoint"),
        ("接通双键第二路，电盒别动", CONTACT, "whole_endpoint"),
        ("双键第２路闭合，电盒保持", CONTACT, "whole_endpoint"),
    ],
)
def test_two_distinct_cases_still_blocked_by_current_validator(study, text, decision, kind):
    assert study._attribution(ROOM, text, decision, NAMES) == kind
    assert target_conflict(ROOM, text, decision, NAMES, paired_channels=True) == "channel_conflict"


@pytest.mark.parametrize(
    "text,decision",
    [
        ("餐厅电盒第1路保持，画灯调到45%", LEVEL),
        ("电盒第1路保持，画灯调到50%", LEVEL),
        ("电盒第3路保持，画灯调到45%", LEVEL),
        ("电盒一个触点保持，画灯调到45%", LEVEL),
        ("电盒保持，双键两个触点接通", CONTACT),
        ("双键第二路接通，电盒一个触点保持", CONTACT),
        ("电盒通道1/2保持，画灯调到45%", LEVEL),
        ("电盒的第1路和2保持，画灯调到45%", LEVEL),
        ("电盒1号触点保持，电盒旁的画灯调到45%", LEVEL),
        ("电盒背光保持，双键第2路闭合", CONTACT),
        ("双键第1路闭合，电盒别动", CONTACT),
        ("双键第2路，电盒别动", CONTACT),
        ("双键第2路闭合，电盒第1路不动", CONTACT),
        ("双键闭合，电盒第2路别动", CONTACT),
        ("电盒保持，双键第2路闭合，再动第1路", CONTACT),
        ("电盒和双键第2路都要闭合", CONTACT),
        ("电盒保持，双键第2路接通", h.Decision("write", CONTACT.steps)),
        ("电盒保持，双键第2路接通", h.Decision("stop")),
        ("电盒保持，双键第2路接通", h.Decision("write", CONTACT.steps, ("画灯",))),
    ],
)
def test_no_transfer_of_channel_numbers(study, text, decision):
    assert study._attribution(ROOM, text, decision, NAMES) is None


def test_wrong_intent_remains_visible_in_comparison(study):
    # A target check cannot establish intent, even if the address is valid.
    def row(text, expected):
        qs = study.intent.turn.questions(ROOM, text)
        codes = ("one", "preserve", "close:2", "named_now")
        probs = [[float(c == v) for c in q["codes"]] for q, v in zip(qs, codes, strict=True)]
        trace = study.intent.score_batch(qs, lambda _: (probs, 1), turn_review=True)
        return (ROOM, text, expected, NAMES, trace)

    text = "电盒不动，双键第2路闭合"
    direct = row(text, CONTACT)
    quoted = row("请翻译：" + text, h.Decision("stop"))
    report = study.compare([direct, quoted])
    assert report["total"]["fixed"] == 1
    assert report["total"]["new_write_errors"] == 1
    assert report["changes"]["whole_endpoint"]["regressed"] == 1
    with pytest.raises(ValueError, match="duplicate_intent_case"):
        study.compare([direct, direct])
    with pytest.raises(ValueError, match="empty_channel_study"):
        study.compare([])
