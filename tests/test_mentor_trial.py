import json
from contextlib import ExitStack, contextmanager

import pytest

from ldm.mentor.intent import agreement, category, intent_questions
from ldm.mentor.local_teacher import _review_answer
from ldm.mentor.protected import _STATUS, ProtectedLab, _ready
from ldm.mentor.trial import EXAMPLES, _connect, compare


def test_only_idle_handshake_can_be_retried():
    calls = []

    @contextmanager
    def factory():
        calls.append("hello")
        if len(calls) == 1:
            raise OSError("lost handshake")
        try:
            yield "ready"
        finally:
            calls.append("close")

    with ExitStack() as stack:
        assert _connect(stack, factory) == "ready"
    assert calls == ["hello", "hello", "close"]


@pytest.mark.parametrize(
    "purpose, action",
    [
        ("咨询或举例", "on"),
        ("保持原样", "off"),
        ("查询状态", "delay_on"),
        ("实际操作", "read"),
        ("unknown", "on"),
    ],
)
def test_reference_cannot_contradict_its_own_purpose(purpose, action):
    raw = json.dumps(
        dict(purpose=purpose, steps=[dict(target="灯T", action=action, value=None)], preserve=[])
    )
    with pytest.raises(ValueError, match="conflicting_reference"):
        _review_answer(raw, "lab")


def test_reference_keeps_tutorial_and_rejects_duplicate_fields():
    raw = '{"purpose":"咨询或举例","steps":[],"preserve":["灯Q"]}'
    assert json.loads(_review_answer(raw, "req")) == dict(request_id="req", steps=[], preserve=["灯Q"])
    with pytest.raises(ValueError, match="duplicate_field"):
        _review_answer('{"purpose":"实际操作",' + raw[1:], "req")
    with pytest.raises(ValueError):
        _review_answer("Here is the plan: " + raw, "req")


def test_intent_prompt_has_neither_proposal_nor_gold():
    batch = intent_questions("打开台灯，壁灯不动", ("台灯", "壁灯"))
    reverse = intent_questions("打开台灯，壁灯不动", ("台灯", "壁灯"), reverse=True)
    assert len(batch) == 2
    for (s, q, c), (s2, q2, c2) in zip(batch, reverse, strict=True):
        assert set(s) == set(s2) == {"原话", "房间灯具", "指定灯具"}
        assert s["原话"] == s2["原话"]
        assert "gold" not in q and "gold" not in q2
        assert c == c2[::-1] and q["options"] == q2["options"][::-1]


@pytest.mark.parametrize(
    "action",
    [
        "unknown",
        "delay_off",
        "bright:",
        "bright:0",
        "bright:101",
        "delay_on:1.5",
        "delay_off:86401",
        "bright:１",
        None,
    ],
)
def test_invalid_codes_never_classify_as_writes(action):
    with pytest.raises(ValueError):
        category(action)


def test_disagreement_can_veto_but_cannot_create_or_repair_an_action():
    actions = [("a", "on"), ("b", "preserve")] * 2
    intents = [("a", "write"), ("b", "leave")] * 2
    names = ("a", "b")
    assert agreement(actions, intents, names) == dict(actions)
    assert agreement(actions, [("a", "leave"), ("b", "leave")] * 2, names) is None
    assert agreement(actions[:-1], intents, names) is None
    assert agreement(actions, intents[:-1] + [("b", "query")], names) is None
    assert agreement(actions, intents, ("a", "a")) is None
    assert agreement(actions, intents, ("a", "c")) is None
    assert agreement(actions[:2] + [("a", "off"), ("b", "preserve")], intents, names) is None


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "observe"},
        {"mode": "redact"},
        {"enabled": False},
        {"modelMounts": ["/model"]},
        {"error": "stale"},
        {"revision": 2},
        {"revision": True},
        {"version": True},
        {"enabled": 1},
        {"modelMounts": ["/cloud-model", "/model"]},
        {"a2aMounts": ["/channel"]},
    ],
)
def test_only_exact_guard_is_accepted(change):
    assert _ready(_STATUS)
    assert not _ready(_STATUS | change)


def test_bridge_fails_closed_for_missing_or_uncorrelated_receipts(monkeypatch):
    obj = ProtectedLab("missing")
    assert not obj.ready()
    payload = dict(request_id="abc", targets=["灯A"], values=[], instruction="打开灯A")
    fake = dict(
        model="claude-opus-5-5",
        completed=1,
        answer=dict(request_id="abc", steps=[], preserve=["灯A"]),
        elapsed_ms=100,
        provider_ms=84,
    )
    for row in (
        {},
        fake | {"completed": 2},
        fake | {"answer": {"request_id": "stale"}},
        fake | {"model": "other"},
    ):
        monkeypatch.setattr(obj, "_exchange", lambda *_: row)
        with pytest.raises(ValueError):
            obj(payload)
        assert obj.receipt is None
    monkeypatch.setattr(obj, "_exchange", lambda *_: fake)
    assert json.loads(obj(payload)) == fake["answer"]
    assert "answer" not in obj.receipt
    with pytest.raises(ValueError):
        obj(payload)
    with pytest.raises(ValueError):
        obj(payload | {"secret": "x"})


def _response(action, target=None):
    return dict(model="home-decision-9b", executed=False, result={"action": action, "target": target})


def test_trial_keeps_private_and_ordinary_inputs_off_cloud():
    def no_cloud():
        pytest.fail("unexpected teacher request")

    def raw(kind, data):
        assert kind == "nine" and data == EXAMPLES[4]
        return _response("future_rule")

    r = compare(5, raw, no_cloud)
    assert r["原因"] == "local_only" and not r["实物写入"] and r["计划"] is None

    def local(kind, data):
        if kind == "nine":
            assert data == EXAMPLES[0]
            return _response("turn_on", "色温灯1")
        return json.dumps(
            dict(
                request_id=data["request_id"],
                steps=[dict(target=data["targets"][0], action="on", value=None)],
                preserve=[],
            )
        )

    assert compare(1, local, no_cloud)["计划"]["步骤"][0]["动作"] == "on"
    with pytest.raises(ValueError):
        compare(0, raw, no_cloud)


def test_teacher_cannot_overrule_a_local_tutorial_veto():
    class Bridge:
        receipt = None

        def ready(self):
            return True

        def __call__(self, data):
            assert "射灯" not in str(data)
            return json.dumps(
                dict(
                    request_id=data["request_id"],
                    steps=[dict(target=data["targets"][0], action="on", value=None)],
                    preserve=[],
                )
            )

    def local(kind, data):
        if kind == "nine":
            return _response("turn_on", "色温灯4")
        return json.dumps(dict(request_id=data["request_id"], steps=[], preserve=data["targets"]))

    bridge = Bridge()
    r = compare(4, local, lambda: bridge)
    assert r["计划"] is None and r["原因"] == "unverified_plan"
    assert r["实物写入"] is False
