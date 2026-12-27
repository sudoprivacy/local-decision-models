import json
from dataclasses import replace

import pytest

from ldm.mentor.choice import questions, training_rows
from ldm.mentor.privacy import Context, Exchange, Rejected
from ldm.mentor.routing import advise

NAMES = ("壁灯", "台灯")
TEXT = "台灯开到45%，20秒后关掉壁灯"


def test_no_labels_in_options_and_label_binding_tracks_permutations():
    rows = questions(TEXT, NAMES)
    assert len(rows) == 2
    assert rows[0][2] == rows[1][2]
    assert all("gold" not in q for _, q, _ in rows)
    assert {"delay_on:20", "delay_off:20", "bright:45", "read", "on", "off", "preserve"} == set(rows[0][2])
    targets = {"台灯": "bright:45", "壁灯": "delay_off:20"}
    data = training_rows(TEXT, NAMES, targets)
    assert len(data) == 4
    for r in data:
        name = json.loads(r["state"])["指定灯具"]
        (q,) = r["questions"]
        assert q["options"][q["gold"]] == {"台灯": "把亮度调到45%", "壁灯": "20秒后关灯"}[name]


@pytest.mark.parametrize(
    "labels",
    [
        {"台灯": "bright:45"},
        {"台灯": "bright:40", "壁灯": "off"},
        {"台灯": "on", "壁灯": "off", "落地灯": "on"},
    ],
)
def test_no_guessing_training_targets(labels):
    with pytest.raises(ValueError):
        training_rows(TEXT, NAMES, labels)


@pytest.mark.parametrize(
    "text,names",
    [
        ("开灯", NAMES),
        ("壁灯", ("灯", "壁灯")),
        ("台灯调到130%", NAMES),
        ("开台灯", ("台灯", "台灯")),
        ("开台灯、壁灯、落地灯", NAMES + ("落地灯",)),
    ],
)
def test_invalid_comparison_scope(text, names):
    with pytest.raises(ValueError):
        questions(text, names)


def test_local_failure_is_not_a_reason_to_export():
    def fail(_):
        raise TimeoutError("sensitive")

    for nine, reason in [(fail, "local_failed"), (lambda t: object(), "verifier_failed")]:
        r = advise(
            "打开台灯",
            context=lambda: Context("a", "b", "r", {"台灯": "D"}, True, False),
            nine=nine,
            verify=fail,
            teacher=fail,
            outbound_ready=lambda: True,
        )
        assert not r.teacher_called and r.reason == reason


def test_revocation_during_verification_invalidates_the_reply():
    ctx = Context("a", "b", "r", {"台灯": "D"}, True, False)

    def verify(plan):
        nonlocal ctx
        ctx = replace(ctx, permit_teacher=False)
        return True

    def teacher(p):
        return json.dumps({"steps": [], "preserve": p["targets"], "request_id": p["request_id"]})

    r = advise(
        "别开台灯",
        context=lambda: ctx,
        nine=lambda _: None,
        verify=verify,
        teacher=teacher,
        outbound_ready=lambda: True,
    )
    assert r.reason == "stale_context" and r.proposal is None


def test_policy_requires_actual_booleans_and_immutable_snapshot():
    lamps = {"台灯": "D"}
    ctx = Context("a", "b", "r", lamps, True, False)
    lamps["台灯"] = "unexpected"
    assert ctx.lamps["台灯"] == "D"
    with pytest.raises(Rejected):
        Exchange("打开台灯", replace(ctx, permit_teacher="false"))
