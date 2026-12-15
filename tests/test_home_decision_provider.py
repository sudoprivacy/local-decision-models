import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "preview", Path(__file__).resolve().parents[1] / "scripts/home_decision_provider.py"
)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


def test_shared_recheck_uses_same_thread_and_fresh_independent_inputs():
    from threading import get_ident
    from types import SimpleNamespace

    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(group_review_manifest="fixture", reuse_group_questions=True,
                                  score_request_purpose=True, purpose_adapter="intent")
    scorer.ensure_loaded = lambda: None
    calls = []
    text = "  灯都关掉  "
    stamp = "2026-12-16T01:00:01+00:00"
    room = dict(observed_at="2026-12-16T01:00:00+00:00", completed_power_changes=[],
                devices=[dict(label=k, display_name=k, product_type=3) for k in ("b", "a")])

    def score(raw, snapshot):
        calls.append(("main", raw, snapshot["observed_at"], get_ident()))
        return {"target": "group", "action": "turn_off"}

    def independent(raw, snapshot):
        assert list(snapshot) == ["observed_at", "lamps"]
        assert snapshot["lamps"] == [{"label": k, "name": k} for k in ("a", "b")]
        calls.append(("independent", raw, snapshot["observed_at"], get_ident()))
        return {"scope": "immediate", "goals": {"a": "off", "b": "off"}}

    scorer.observed_room, scorer._shared_review = score, independent
    ref = scorer.room_request(text, room, None)["group_review_ref"]
    new = dict(room, observed_at=stamp)
    assert scorer.room_request(text, new, ref)["independent_group_review"]["ref"] == ref
    assert calls == [("main", text, room["observed_at"], get_ident()), ("main", text, stamp, get_ident()),
                     ("independent", text, stamp, get_ident())]
    assert "independent_group_review" not in scorer.room_request(text, new, ref)
    assert "independent_group_review" not in scorer.room_request(text + "！", new, ref)


def test_parallel_review_only_for_one_matching_recheck_and_without_plan(monkeypatch):
    from threading import Event
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(reuse_group_questions=True, parallel_group_review=True,
                                  score_request_purpose=True, purpose_adapter="intent",
                                  scene_intent_adapter="scene", trained_group_review_socket="fixture")
    scorer.ensure_loaded = lambda: None
    room = {"observed_at": "2026-12-16T01:00:00+00:00", "completed_power_changes": [], "devices": [
        {"label": str(i), "display_name": f"灯{i}", "product_type": kind} for i, kind in ((2, 3), (3, 7), (1, 3))
    ]}
    def obs(**kwargs):
        return {"room": {**room, **kwargs}, "scene_catalog": {"scenes": []}}

    raw = "  把两盏灯都打开。 "
    started, unblock = Event(), Event()
    calls = []
    def independent(text, frame):
        calls.append((text, frame))
        started.set()
        assert unblock.wait(5)
        return {"scope": "unverified", "goals": {}}

    stamp = "2026-12-16T01:00:01+00:00"
    def score(text, observation):
        if observation["room"]["observed_at"] == stamp and not unblock.is_set():
            assert started.wait(5)
            unblock.set()
        return {"target": "group", "action": "turn_on"}

    scorer.room_with_scenes = score
    scorer.score_group_power_review = independent
    def start():
        return scorer.room_request(raw, obs(), None)["group_review_ref"]

    ref = start()
    assert not calls
    result = scorer.room_request(raw, obs(observed_at=stamp), ref)
    assert calls == [(raw, {"observed_at": stamp, "lamps": [
        {"label": str(i), "name": f"灯{i}"} for i in (1, 2)]})]
    assert result["independent_group_review"] == {"ref": ref, "advice": {"scope": "unverified", "goals": {}}}
    assert "independent_group_review" not in scorer.room_request(raw, obs(), ref)
    assert "independent_group_review" not in scorer.room_request(raw.strip(), obs(), start())
    assert "independent_group_review" not in scorer.room_request(raw, obs(completed_power_changes=["changed"]), start())
    start()
    assert "independent_group_review" not in scorer.room_request(raw, obs(), "other")
    assert len(calls) == 1
    scorer.score_group_power_review = lambda *_: (_ for _ in ()).throw(OSError("lost worker"))
    ref = start()
    with pytest.raises(OSError, match="lost worker"):
        scorer.room_request(raw, obs(), ref)
    assert "independent_group_review" not in scorer.room_request(raw, obs(), ref)


def test_ballot_reuses_only_ordered_predictions_not_independent_write_review(monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_resident_group_review as verifier
    from home_group_ballot import checked_group

    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(reuse_group_questions=True, score_request_purpose=True, purpose_adapter="intent",
                                  trained_group_review_socket="fixture")
    scorer.ensure_loaded = lambda: None
    calls = []
    direction = ["turn_on"]
    current = {"observed_at": "2026-12-15T10:00:00+00:00", "completed_power_changes": [], "devices": [
        {"label": str(i), "display_name": f"灯{i}", "product_type": 3, "online": True,
         "state": {"power": False}} for i in (1, 2)
    ]}
    later = {**current, "observed_at": "2026-12-15T10:00:01+00:00"}

    def infer(path, text, frame):
        calls.append((text, frame["observed_at"]))
        return dict(schema=verifier.SCHEMA, model="home-decision-9b", executed=False, mode="advice",
                    observed_at=frame["observed_at"], scope="immediate", goals={"1": "on", "2": "on"},
                    inference_ms=17)

    def choose(specs):
        return (direction[0], next(k for k in specs[1][2] if k)), 3

    def read(text, room):
        group, ms = checked_group(text, room, choose, scorer.score_group_power_review,
                                  reuse_positions=scorer.ballot_positions)
        return {**(group or {"action": "clarify"}), "inference_ms": ms, "observed_at": room["observed_at"]}

    scorer.observed_room = read
    monkeypatch.setattr(verifier, "trained_group_review", infer)
    raw = "  把灯都打开。 "

    def start():
        result = scorer.room_request(raw, current, None)
        assert result["inference_ms"] == 20
        return result["group_review_ref"]

    ref = start()
    fast = scorer.room_request(raw, later, ref)
    assert fast["action"] == "turn_on" and fast["inference_ms"] == 3 and fast["reused_question_count"] == 2
    assert fast["observed_at"] == later["observed_at"] and calls == [(raw, current["observed_at"])]
    frame = {"observed_at": later["observed_at"], "lamps": [{"label": str(i), "name": f"灯{i}"} for i in (1, 2)]}
    assert scorer.score_group_power_review(raw, frame)["inference_ms"] == 17
    assert calls == [(raw, current["observed_at"]), (raw, later["observed_at"])]
    assert scorer.room_request(raw, later, ref)["inference_ms"] == 20
    for change in ("raw", "power", "order", "alias", "history"):
        fresh = deepcopy(later)
        if change == "power":
            fresh["devices"][0]["state"]["power"] = True
        elif change == "order":
            fresh["devices"].reverse()
        elif change == "alias":
            fresh["devices"][1]["display_name"] = "other"
        elif change == "history":
            fresh["completed_power_changes"] = ["updated"]
        assert scorer.room_request(raw.strip() if change == "raw" else raw, fresh, start())["inference_ms"] == 20
    ref = start()
    direction[0] = "turn_off"
    assert scorer.room_request(raw, later, ref)["action"] == "clarify"


def test_group_question_reuse_requires_a_fresh_matching_one_time_reference(monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_target_score

    scorer = object.__new__(preview.Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="left"))
    scorer.args = SimpleNamespace(reuse_group_questions=True, score_request_purpose=True, purpose_adapter="intent")
    calls = []

    def single(engine, state, question):
        calls.append(question["question"])
        return {"probabilities": [0.75, 0.25], "latency_ms": 7}

    def batch(engine, rows):
        calls.append("members")
        return [[0.75, 0.25] for _ in rows], 9

    monkeypatch.setattr(home_target_score, "score_options", single)
    monkeypatch.setattr(home_target_score, "score_option_rows", batch)
    monkeypatch.setattr(home_target_score, "option_probabilities", lambda r: r)
    now = [50]
    monkeypatch.setattr(preview, "time", SimpleNamespace(monotonic=lambda: now[0]))
    frame = {"observed_at": "t1", "devices": ["a", "b"], "completed_power_changes": []}
    text = "  把所有灯打开  "
    role = ["member"]

    def score(raw, current):
        for name, state in [("purpose", raw), ("direction", raw), ("live", current)]:
            scorer.choose({"raw": state}, {"question": name, "options": ["A", "B"]},
                          ["on", "off"], require_full_input=True, purpose=name == "purpose")
        specs = [({"text": raw}, name, {"on": "A", "off": "B"}) for name in current["devices"]]
        answers, _ = scorer.option_votes(specs, role[0])
        assert list(answers) == ["on", "on"]
        return {"target": "group", "action": "turn_on"}

    scorer.observed_room = score
    def start():
        result = scorer.room_request(text, frame, None)
        calls.clear()
        return result["group_review_ref"]

    fresh = {**frame, "observed_at": "t2"}
    ref = start()
    assert scorer.room_request(text, fresh, ref)["reused_question_count"] == 3
    assert calls == ["purpose", "live"]
    assert scorer.room_request(text, fresh, ref)["reused_question_count"] == 0
    for raw, observation in [(text.strip(), fresh), (text, {**fresh, "devices": ["b", "a"]}),
                             (text, {**fresh, "completed_power_changes": ["new"]})]:
        ref = start()
        assert scorer.room_request(raw, deepcopy(observation), ref)["reused_question_count"] == 0
    ref = start()
    role[0] = "default"
    assert scorer.room_request(text, fresh, ref)["reused_question_count"] == 1
    assert calls == ["purpose", "live", "members"]
    ref = start()
    now[0] += 11
    assert scorer.room_request(text, fresh, ref)["reused_question_count"] == 0
    ref = start()
    assert scorer.room_request(text, fresh, "e" * 32)["reused_question_count"] == 0
    ref = start()
    scorer.room_with_scenes = lambda raw, data: score(raw, data["room"])
    scene = {"room": frame, "scene_catalog": {"revision": "a"}}
    assert "group_review_ref" not in scorer.room_request(text, scene, None)
    assert scorer.room_request(text, fresh, ref)["reused_question_count"] == 0
    scorer.args.scene_intent_adapter = "scene"
    ref = scorer.room_request(text, scene, None)["group_review_ref"]
    changed = {"room": fresh, "scene_catalog": {"revision": "b"}}
    assert scorer.room_request(text, changed, ref)["reused_question_count"] == 0
    scorer.args.purpose_adapter = None
    assert "group_review_ref" not in scorer.room_request(text, frame, None)
    scorer.args.purpose_adapter = "intent"
    scorer.args.reuse_group_questions = False
    assert scorer.room_request(text, fresh, None) == {"target": "group", "action": "turn_on"}


def test_exact_duplicate_batches_only_reuse_complete_votes_during_an_eligible_request(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_target_score

    scorer = object.__new__(preview.Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="left"))
    scorer.args = SimpleNamespace(reuse_group_questions=True, score_request_purpose=True, purpose_adapter="intent")
    calls = []

    def infer(engine, rows):
        calls.append(rows)
        return [[0.25, 0.75] for _ in rows], 9

    monkeypatch.setattr(home_target_score, "score_option_rows", infer)
    monkeypatch.setattr(home_target_score, "option_probabilities", lambda r: r)
    frame = {"observed_at": "t0", "devices": [], "completed_power_changes": []}

    def ask(raw, current):
        specs = [({"raw": raw}, q, {False: "no", True: "yes"}) for q in ("on", "off")]
        one, ms = scorer.option_votes(specs, "default")
        assert next(one) is True and ms == 9
        two, ms = scorer.option_votes(specs, "default")
        assert list(two) == [True, True] and ms == 9
        three, ms = scorer.option_votes(specs, "default")
        assert list(three) == [True, True] and ms == 0
        for role, versions in (("member", specs), ("default", specs[::-1]), ("scene_intent", specs),
                                ("scene_intent", specs), ("purpose", specs), ("purpose", specs)):
            answers, ms = scorer.option_votes(versions, role)
            assert list(answers) == [True, True] and ms == 9
        return dict(target="clarify", action="clarify")

    scorer.observed_room = ask
    for n in (1, 2):
        scorer.room_request("  raw message  ", frame, None)
        assert len(calls) == n * 8
        assert scorer._pending_group is None and scorer._new_scores is None
        assert all(s == {"raw": "  raw message  "} for rows in calls for s, _ in rows)


def test_scene_request_keeps_original_text_revision_and_role_boundaries(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    raw = "请让我进入接待模式"
    frame = {"revision": "a" * 64, "scenes": [{"id": "s1", "name": "接待", "description": "点亮灯具"}]}
    system = {"role": "system", "content": preview.SCENE_CATALOG_PREFIX + json.dumps(frame)}
    user = {"role": "user", "content": raw}
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(scene_intent_adapter="isolated-adapter")
    stages = []

    def score(specs, role):
        (state, _, options), = specs
        assert state["用户原话"] == raw
        stages.append(role)
        selected = True if role == "scene_intent" else "s1"
        assert selected in options
        return iter([selected]), 30

    scorer.option_votes = score
    observed = preview.read_observation([system, user])
    assert scorer.registered_scene(raw, observed) == {
        "mode": "advice", "model": preview.MODEL, "revision": frame["revision"],
        "scene_id": "s1", "action": "run_scene", "inference_ms": 60, "executed": False,
    }
    assert stages == ["scene_intent", "default"]
    with pytest.raises(ValueError):
        preview.read_observation([user, system])
    bad = {**frame, "scenes": [{**frame["scenes"][0], "nodes": [12]}]}
    with pytest.raises(ValueError):
        preview.read_observation([{**system, "content": preview.SCENE_CATALOG_PREFIX + json.dumps(bad)}, user])

    def tied():
        raise preview.TiedDecision(0)
        yield

    scorer.option_votes = lambda specs, role: (tied(), 44)
    assert scorer.registered_scene(raw, observed) == {
        "mode": "advice", "model": preview.MODEL, "revision": frame["revision"],
        "scene_id": None, "action": "clarify_scene", "inference_ms": 44, "executed": False,
    }


@pytest.mark.parametrize(("length", "left_padding", "training", "extra", "optimized"), [
    (900, True, False, {}, True),
    (899, True, False, {}, False),
    (1024, False, False, {}, False),
    (1024, True, True, {}, False),
    (1024, True, False, {"labels": [1]}, False),
    (1024, True, False, {"logits_to_keep": 4}, False),
    (1024, True, False, {"input_ids": None}, False),
])
def test_last_token_readout_only_changes_supported_inference(length, left_padding, training, extra, optimized):
    from types import SimpleNamespace

    kwargs = {"input_ids": SimpleNamespace(shape=(1, length)), "decision_meta": {"left_padding": left_padding}, **extra}
    original = kwargs.copy()
    result = preview.last_token_readout(SimpleNamespace(training=training), (), kwargs)
    if optimized:
        assert result == ((), {**kwargs, "logits_to_keep": 1})
    else:
        assert result is None
    assert kwargs == original


def test_resident_worker_keeps_the_same_engine_between_turns(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    load = Mock(return_value=object())
    monkeypatch.setitem(sys.modules, "home_target_score", SimpleNamespace(load_engine=load))
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(base_model="base", adapter="adapter", idle_seconds=0)
    scorer.engine = None
    scorer.ensure_loaded()
    scorer.last_use -= 86400
    scorer.release_if_idle()
    scorer.ensure_loaded()
    load.assert_called_once_with("base", "adapter")
    assert scorer.engine is load.return_value


@pytest.mark.parametrize("kind,channel", [("panel_channel", 6), ("relay_channel", 2)])
def test_channel_observation_binds_one_typed_contact(kind, channel):
    obs = dict(device_kind=kind, device_index=1, channel=channel, online=True, contact_closed=False)
    text = "闭合办公室双路继电器1第2路触点" if kind == "relay_channel" else "闭合办公室开关面板1第6路触点"

    def frames(value):
        return [
            {"role": "system", "content": preview.CHANNEL_OBSERVATION_PREFIX + json.dumps(value)},
            {"role": "user", "content": text},
        ]

    assert preview.read_observation(frames(obs)) == obs
    for invalid in ({"contact_closed": 0}, {"device_kind": "light"}, {"channel": 0}, {"channel": channel + 1},
                    {"device_index": True}, {"online": False}, {"gateway_id": 123}):
        with pytest.raises(ValueError):
            preview.read_observation(frames({**obs, **invalid}))
    scorer = object.__new__(preview.Scorer)

    def choose(state, question, actions):
        assert state["user_request"] == text and state["channel"] == channel
        assert state["current_contact"] == "断开" and len(actions) == len(question["options"])
        return "close_contact", 4

    scorer.choose = choose
    result = scorer.observed_channel(text, obs)
    assert result["channel"] == channel and result["model_action"] == "close_contact"
    assert result["executed"] is False


def test_device_query_selects_between_sensor_properties_and_preserves_raw_request():
    target = {"device_kind": "motion_lux_sensor"}
    original = "查看办公室移动照度传感器1的照度"

    def frame(target):
        return [
            {"role": "system", "content": preview.DEVICE_QUERY_PREFIX + json.dumps(target)},
            {"role": "user", "content": original},
        ]

    assert preview.read_observation(frame(target)) == target
    with pytest.raises(ValueError):
        preview.read_observation(frame({**target, "node_id": 10}))
    with pytest.raises(ValueError):
        preview.read_observation(frame({"device_kind": "motor"}))
    scorer = object.__new__(preview.Scorer)

    def choose(state, question, options):
        assert state["user_request"] == original and state["device_kind"] == target["device_kind"]
        assert options == ["read_motion", "read_illuminance", "clarify"]
        return "read_illuminance", 2

    scorer.choose = choose
    result = scorer.device_query(original, target)
    assert result["executed"] is False and result["model_action"] == "read_illuminance"


def test_decision_uses_current_text_verbatim():
    assert (
        preview.last_user_text(
            [
                {"role": "user", "content": "旧请求"},
                {"role": "assistant", "content": "旧建议"},
                {"role": "user", "content": [{"type": "text", "text": "这次开灯"}]},
            ]
        )
        == "这次开灯"
    )


def test_curtain_observation_key_order_does_not_change_model_input():
    from itertools import permutations

    obs = {"online": True, "calibrated": True, "position": 5, "target": 5}
    frames = []
    scorer = object.__new__(preview.Scorer)

    def capture(state, question, actions):
        frames.append(json.dumps(state, ensure_ascii=False))
        return "clarify", 1

    scorer.choose = capture
    for ordered in permutations(obs):
        state = {k: obs[k] for k in ordered}
        scorer.observed_curtain("怎么让帘子停在一半？", state)
    assert len(frames) == 24 and len(set(frames)) == 1


@pytest.mark.parametrize(
    ("text", "extra", "suggested"),
    [
        ("把办公室窗帘调到5%", {}, 5),
        ("  劳驾，帘子停在八成半就行。  ", {}, 85),
        ("留在原处，不要移到一半。", {}, None),
        ("请解释窗帘停在四分之一是什么意思。", {}, None),
        ("先前说的10%作废，改停在25%。", {}, 25),
        ("把办公室窗帘调到105%", {}, None),
        ("不要把办公室窗帘调到5%", {}, None),
        ("把办公室窗帘调到5%", {"target": 15}, None),
        ("把办公室窗帘调到5%", {"calibrated": False}, None),
        ("把办公室窗帘调到5%", {"online": False}, None),
    ],
)
def test_curtain_suggestion_uses_current_observation_and_valid_absolute_request(text, extra, suggested):
    state = {"online": True, "calibrated": True, "position": 0, "target": 0, **extra}
    messages = [
        {"role": "system", "content": preview.CURTAIN_OBSERVATION_PREFIX + json.dumps(state)},
        {"role": "user", "content": text},
    ]
    scorer = object.__new__(preview.Scorer)

    def choose(observation, question, actions, **kwargs):
        assert observation.get("user_request", observation.get("员工原话")) == text
        if "devices" in observation:
            assert observation["devices"][0]["target"] == state["target"]
            return "set_position", 7
        assert kwargs == {"require_full_input": True, "purpose": True}
        if "speech" in actions:
            if text in ("不要把办公室窗帘调到5%", "留在原处，不要移到一半。"):
                return "defer", 2
            if text == "请解释窗帘停在四分之一是什么意思。":
                return "speech", 2
            return (1 if text == "先前说的10%作废，改停在25%。" else 0), 2
        assert "move" in actions
        return "move", 3

    scorer.choose = choose
    result = scorer.observed_curtain(text, preview.read_observation(messages))
    assert result["proposed_position"] == suggested and result["executed"] is False


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "tool", "content": "on"}],
        [{"role": "user", "content": [{"type": "image_url"}]}],
        [{"role": "user", "content": [{"type": "text", "text": "开灯"}, {"type": "text"}]}],
        [{"role": "user", "content": "a" * 513}],
    ],
)
def test_unusable_turn_rejected(messages):
    with pytest.raises(ValueError):
        preview.last_user_text(messages)


@pytest.mark.parametrize("power", [True, False])
@pytest.mark.parametrize("lamp_name", [None, "走廊灯7"])
def test_observed_power_goes_into_scorer_without_fixture_state(power, lamp_name):
    scorer = object.__new__(preview.Scorer)
    scorer.state = {"property_schema": {}, "decision_rules": {}}
    scorer.question, scorer.actions = {}, ["turn_on", "keep"]
    seen = []

    def choose(state, question, actions):
        seen.append(state)
        return ("keep" if state["devices"][0]["properties"]["p"] else "turn_on"), 17

    scorer.choose = choose
    text = "打开" + (lamp_name or "办公室演示灯")
    reading = {"online": True, "power": power}
    if lamp_name is not None:
        reading["lamp_name"] = lamp_name
    observation = {
        "role": "system",
        "content": preview.OBSERVATION_PREFIX + json.dumps(reading),
    }
    turn = {"role": "user", "content": text}
    result = scorer.observed_power(text, preview.read_observation([observation, turn]))
    assert seen[0]["user_request"] == text and result["power_before"] is power
    assert seen[0]["devices"][0]["id"] == (lamp_name or "demo-light")
    assert result.get("lamp_name") == lamp_name
    assert result["mode"] == "advice" and result["executed"] is False
    assert (
        "proposed_call" not in result and preview.read_observation([{**observation, "role": "user"}]) is None
    )
    with pytest.raises(ValueError):
        preview.read_observation([observation, observation, turn])

def test_room_model_keeps_all_observations_and_original_turn(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    obs = {"observed_at": "2026-01-01T00:00:00+00:00", "devices": [
        {"label": "灯一", "online": True, "product_type": 3, "state": {"power": False}},
        {"label": "传感器一", "online": None, "product_type": 138, "state": {}},
    ]}
    text = "这边有点暗，能把灯一点亮吗？"
    def frame(observation, prefix=preview.ROOM_INVENTORY_PREFIX):
        return [{"role": "system", "content": prefix + json.dumps(observation)},
                {"role":"user", "content":text}]
    scorer = object.__new__(preview.Scorer)
    seen = []
    def choose(state, question, actions, *, require_full_input):
        assert require_full_input
        if ("room", "list_devices") in actions:
            assert state["用户原话"] == text
            return None, 3
        seen.append(state)
        assert state["用户原话"] == text and set(state["设备"]) == {"灯一", "传感器一"}
        assert state["设备"]["传感器一"]["illuminance_lux"] is None
        return ("灯一" if len(seen) == 1 else "turn_on"), 5
    scorer.choose = choose
    result = scorer.observed_room(text, preview.read_observation(frame(obs)))
    assert (result["target"], result["action"], result["inference_ms"], result["executed"]) == ("灯一","turn_on",13,False)
    assert len(seen) == 2 and seen[1]["选中的设备"] == "灯一"
    seen.clear()
    legacy = scorer.observed_room(text, preview.read_observation(frame(obs, preview.ROOM_OBSERVATION_PREFIX)))
    assert (legacy["target"], legacy["action"], legacy["inference_ms"]) == ("灯一", "turn_on", 10)
    with pytest.raises(ValueError):
        preview.read_observation(frame({**obs, "devices": [{**obs["devices"][0], "node_id": 123}]}))
    with pytest.raises(ValueError):
        preview.read_observation(frame({**obs, "devices": [obs["devices"][0], obs["devices"][0]]}))


@pytest.mark.parametrize("intent,name,expected,room_calls", [
    (False, None, "read_power", 1), (None, None, "clarify_scene", 0),
    (True, None, "clarify_scene", 0), (True, "r1", "run_scene", 0),
])
def test_one_http_turn_routes_registered_scenes_and_ordinary_requests(
    monkeypatch, intent, name, expected, room_calls,
):
    import http.client
    from http.server import HTTPServer
    from threading import Thread
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    text = "  这是收到的原话  "
    room = {"observed_at": "2026-01-01T00:00:00+00:00", "devices": [
        {"label": "桌灯", "online": True, "product_type": 3, "state": {"power": True}}]}
    catalog = {"revision": "9" * 64, "scenes": [{"id": "r1", "name": "迎宾", "description": "点亮桌灯"}]}
    envelope = {"room_schema": "v3", "room": room, "catalog": catalog}
    messages = [{"role": "system", "content": preview.ROOM_WITH_SCENES_PREFIX + json.dumps(envelope)},
                {"role": "user", "content": text}]
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(scene_intent_adapter="test")
    stages = []

    def votes(specs, role):
        assert specs[0][0]["用户原话"] == text
        stages.append(role)
        return iter([intent if role == "scene_intent" else name]), 6

    def ordinary(raw, snapshot):
        assert raw == text and snapshot["devices"] == room["devices"]
        stages.append("ordinary_room")
        return dict(target="桌灯", action="read_power", inference_ms=10, executed=False, observed_at=room["observed_at"])

    scorer.option_votes, scorer.observed_room = votes, ordinary
    with HTTPServer(("127.0.0.1", 0), preview.Handler) as server:
        server.authorization, server.score = b"Bearer test", scorer
        worker = Thread(target=server.handle_request)
        worker.start()
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps({"model": preview.MODEL, "messages": messages}),
                         {"Authorization": "Bearer test", "Content-Type": "application/json"})
            response = conn.getresponse()
            body = json.loads(response.read())
            assert response.status == 200, body
        finally:
            conn.close()
            worker.join(5)
    advice = json.loads(body["choices"][0]["message"]["content"])
    default_votes = int(intent is True) + int(intent is True and name is None)
    assert stages.count("default") == default_votes and stages.count("ordinary_room") == room_calls
    assert advice["action"] == expected and advice["executed"] is False
    assert advice["inference_ms"] == 6 + 6 * default_votes + 10 * room_calls


def test_scene_room_does_not_accept_nested_frames_or_device_commands():
    envelope = {"room_schema": "v3", "room": {"devices": [], "observed_at": "2026-01-01T00:00:00+00:00"},
                "catalog": {"revision": "9" * 64, "scenes": []}}
    for invalid in ({**envelope, "room_schema": "with_scenes.v1"}, {**envelope, "execute": True}):
        messages = [{"role": "system", "content": preview.ROOM_WITH_SCENES_PREFIX + json.dumps(invalid)},
                    {"role": "user", "content": "开始"}]
        with pytest.raises(ValueError):
            preview.read_observation(messages)


def test_scene_members_use_real_votes_preserve_raw_text_and_reject_duplicate_addresses(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    catalog_entry = {"id": "s", "name": "收工", "description": "按已登记步骤处理房间"}
    raw = "  执行收工  "
    steps = [
        {"label": "灯一", "property": "power", "goal": False, "before": True, "channel": None},
        {"label": "帘一", "property": "position_percent", "goal": 50, "before": 25, "channel": None},
        {"label": "面板一", "property": "channel_power", "goal": False, "before": True, "channel": 1},
    ]
    frame = {"revision": "b"*64, "scene": catalog_entry, "steps": steps, "observed_at": "2026-01-01T00:00:00Z"}
    def parse(body):
        return preview.read_observation([{"role": "system", "content": preview.SCENE_STEPS_PREFIX + json.dumps(body)},
                                         {"role": "user", "content": raw}])["scene_steps"]
    def score(specs, role):
        assert role == "default" and len(specs) == 3
        for (state, _, options), step in zip(specs, steps):
            assert state["用户原话"] == raw and state["本步骤设备"] == step["label"] and "keep" in options
        return iter(["turn_off", "position", "keep"]), 123
    scorer = object.__new__(preview.Scorer)
    scorer.option_votes = score
    result = scorer.score_scene_steps(raw, parse(frame))
    assert [s["action"] for s in result["steps"]] == ["turn_off", "position", "keep"]
    assert result["executed"] is False and result["inference_ms"] == 123 and result["revision"] == frame["revision"]
    for invalid in ([steps[0], steps[0]], [{**steps[1], "goal": True}], [{**steps[2], "channel": True}],
                    [{**steps[0], "before": False}], [{**steps[0], "node_id": 12}]):
        with pytest.raises(ValueError):
            parse({**frame, "steps": invalid})


def test_unknown_room_schema_does_not_fall_back_to_the_synthetic_preview():
    messages = [
        {"role": "system", "content": "residential.room.observation.v6\n{}"},
        {"role": "user", "content": "我觉得有点暗"},
    ]
    with pytest.raises(ValueError, match="unsupported residential observation schema"):
        preview.read_observation(messages)
    assert preview.read_observation(messages[1:]) is None


def test_room_request_purpose_enabled_on_employee_history_frame():
    from types import SimpleNamespace
    from unittest.mock import Mock

    raw = "  只把「撤回上次操作」译成英文。  "
    payload = dict(observed_at="2026-12-10T08:00:00Z", devices=[
        dict(label="灯1", product_type=3, online=True, state={"power": True})],
        completed_power_changes=[dict(label="灯1", before=False, after=True)], latest_change="灯1")
    obs = preview.read_observation([
        {"role": "system", "content": preview.ROOM_HISTORY_PREFIX + json.dumps(payload)},
        {"role": "user", "content": raw}])
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True)
    scorer.choose = Mock(return_value=("text", 12))
    result = scorer.observed_room(raw, obs)
    assert result["action"] == "text_request" and result["target"] is None
    assert result["inference_ms"] == 12 and result["executed"] is False
    scorer.choose.assert_called_once()
    assert scorer.choose.call_args.args[0]["员工原话"] == raw
    assert scorer.choose.call_args.kwargs["require_full_input"] is True



def test_retained_room_uses_existing_contract_only_for_clients_without_history(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import home_room_selection_v3

    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(retain_room_v3=True, score_request_purpose=True, review_room_adjustments=True)
    scorer.choose = Mock(return_value=("text", 3))
    raw = "  请介绍一下办公室的设备。  "
    stamp = "2026-12-10T08:00:00Z"
    devices = [{"label": "灯1", "product_type": 3, "online": True, "state": {"power": False}}]
    room = {"observed_at": stamp, "devices": devices}
    retained = Mock(return_value={"target": "room", "action": "list_devices", "inference_ms": 2})
    monkeypatch.setattr(home_room_selection_v3, "select_room_action", retained)
    def observed(prefix, state):
        messages = [{"role": "system", "content": prefix + json.dumps(state)}, {"role": "user", "content": raw}]
        return scorer.observed_room(raw, preview.read_observation(messages))
    assert observed(preview.ROOM_GROUP_PREFIX, room)["action"] == "list_devices"
    assert retained.call_args.args[:2] == (raw, room)
    assert retained.call_args.kwargs == {"include_inventory": True, "include_groups": True}
    assert observed(preview.ROOM_HISTORY_PREFIX, {**room, "completed_power_changes": [], "latest_change": None})["action"] == "text_request"
    assert retained.call_count == 1 and scorer.choose.call_count == 1
    assert scorer.choose.call_args.args[0]["员工原话"] == raw


def test_room_with_tied_model_scores_requests_clarification(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_room_selection

    scorer = object.__new__(preview.Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="raise"))
    scores = iter([{"probabilities": [0.9, 0.1], "latency_ms": 3},
                   {"probabilities": [0.5, 0.5], "latency_ms": 7}])
    monkeypatch.setitem(sys.modules, "home_target_score",
                        SimpleNamespace(load_engine=None, score_options=lambda *args: next(scores)))

    def select(text, room, choose, **kw):
        choose({}, "范围", {"one": "甲", "two": "乙"})
        return choose({}, "目标", {"one": "甲", "two": "乙"})

    monkeypatch.setattr(home_room_selection, "select_room_action", select)
    reply = scorer.observed_room("模拟查询", {"observed_at": "2026-12-06T00:00:00Z", "devices": []})
    assert reply["target"] == reply["action"] == "clarify"
    assert reply["reason"] == "tied_model_scores" and reply["inference_ms"] == 10
    assert reply["executed"] is False



def test_v3_employee_turn_grounds_curtain_goal_without_power_history(monkeypatch):
    from types import SimpleNamespace
    import home_room_selection

    raw = "  窗帘停到二十分之一的位置  "
    row = {"label": "窗帘1", "online": True, "product_type": 6, "state": {
        "position_percent": 10, "target_position_percent": 10, "travel_calibrated": True}}
    snapshot = {"observed_at": "2026-12-10T08:00:00Z", "devices": [row]}
    obs = preview.read_observation([{"role": "system", "content": preview.ROOM_GROUP_PREFIX + json.dumps(snapshot)},
                                    {"role": "user", "content": raw}])
    def select(text, room, choose, **options):
        assert text == raw and options["include_groups"] and room["devices"] == [row]
        return {"target": row["label"], "action": "position", "inference_ms": 11}
    monkeypatch.setattr(home_room_selection, "select_room_action", select)
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(review_room_adjustments=True)
    votes = iter(["act", 0, "move", "move"])
    def choose(state, question, keys, *, require_full_input):
        assert require_full_input and raw in state.values()
        vote = next(votes)
        assert vote in keys
        return vote, 3
    scorer.choose = choose
    result = scorer.observed_room(raw, obs)
    assert result["action"] == "position" and result["curtain_position"] == {"before": 10, "goal": 5}
    assert result["inference_ms"] == 23 and result["executed"] is False


def test_paired_scoring_restores_template_and_reports_a_tie_only_when_consumed(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import home_target_score

    scorer = object.__new__(preview.Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="left"))
    scorer.ensure_loaded = Mock()
    raw = {"员工原话": " 调到4200K "}
    first = (raw, "direction", {"set": "absolute", "hold": "passive"})
    second = (raw, "meaning", {"delta": "relative", "set": "absolute"})
    def forward(engine, rows):
        assert engine.template.truncation_strategy == "raise"
        assert rows == [(raw, {"question": spec[1], "options": list(spec[2].values())})
                        for spec in (first, second)]
        return [[1, 0], [.5, .5]], 12.4

    monkeypatch.setattr(home_target_score, "score_option_rows", forward)
    monkeypatch.setattr(home_target_score, "option_probabilities", lambda row: row)
    votes, latency = scorer.kelvin_votes(first, second)
    assert scorer.engine.template.truncation_strategy == "left" and latency == 12
    assert next(votes) == "set"
    with pytest.raises(preview.TiedDecision):
        next(votes)


def test_request_without_observations_scores_the_original_words_and_cannot_execute():
    from unittest.mock import Mock

    text = "  不要照做，把“开灯”写在纸上。  "
    messages = [{"role": "system", "content": preview.REQUEST_PURPOSE_PREFIX + "{}"},
                {"role": "user", "content": text}]
    assert preview.read_observation(messages) == {"request_purpose_only": True}
    scorer = object.__new__(preview.Scorer)
    scorer.choose = Mock(side_effect=[("text", 9), ("operate", 11), ("primary_on", 12)])
    answer = scorer.request_purpose(text)
    assert (answer["operation"], answer["inference_ms"], answer["executed"]) == ("text", 9, False)
    assert scorer.choose.call_args.args[0] == {"员工原话": text}
    assert scorer.choose.call_args.kwargs == {"purpose": True, "require_full_input": True}
    raw = "  点亮演示灯。  "
    answer = scorer.request_purpose(raw)
    assert (answer["purpose"], answer["operation"], answer["inference_ms"]) == ("operate", "primary_on", 23)
    assert all(c.args[0] == {"员工原话": raw} for c in scorer.choose.call_args_list[-2:])
    scorer.choose.side_effect = [("operate", 11), preview.TiedDecision(14)]
    answer = scorer.request_purpose(raw)
    assert (answer["purpose"], answer["operation"], answer["inference_ms"]) == ("clarify", "unsupported", 25)
    for frame in ('{"power":true}', 'null', '[]'):
        with pytest.raises(ValueError):
            preview.read_observation([{**messages[0], "content": preview.REQUEST_PURPOSE_PREFIX + frame}, messages[1]])

def test_kelvin_goal_frame_preserves_v5_behavior_and_reviews_the_room_selected_lamp(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import home_room_request_purpose as purpose

    text = "把阅读灯打开，色温设为4000K。"
    payload = dict(observed_at="2026-12-13T07:00:00Z", devices=[
        dict(label="灯1", display_name="阅读灯", product_type=3, online=True,
             state={"power": False, "color_temperature_kelvin": 4000})],
        completed_power_changes=[], latest_change=None, brightness_request={"step_pp": 10, "amounts": []})
    def parse(prefix, value):
        return preview.read_observation([{"role": "system", "content": prefix + json.dumps(value)},
                                         {"role": "user", "content": text}])
    first = Mock(return_value={"target": "灯1", "action": "clarify", "inference_ms": 700})
    monkeypatch.setattr(purpose, "select_purpose_action", first)
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True)
    scorer.option_votes = Mock(return_value=(["on", 4000, "on", 4000], 400))
    old = scorer.observed_room(text, parse(preview.ROOM_BRIGHTNESS_PREFIX, payload))
    assert old["action"] == "clarify" and old["inference_ms"] == 700
    scorer.option_votes.assert_not_called()
    frame = parse(preview.ROOM_LAMP_GOALS_PREFIX, payload | {"lamp_kelvin_choices": {"灯1": [2700, 4000]}})
    catalog = {"revision": "1" * 64, "scenes": [{"id": "end", "name": "离场", "description": "登记的收工操作"}]}
    def wrapped(choices):
        return parse(preview.ROOM_WITH_SCENES_PREFIX, {
            "room_schema": "lamp_goals", "room": {**payload, "lamp_kelvin_choices": choices}, "catalog": catalog,
        })
    assert wrapped({"灯1": [2700, 4000]})["room"] == frame
    scorer.registered_scene = Mock(return_value={"action": "delegate", "inference_ms": 11})
    through = scorer.room_with_scenes(text, wrapped({"灯1": [2700, 4000]}))
    assert through["scene_routing_ms"] == 11 and through["room_kelvin"]["goal"] == 4000
    reviewed = scorer.observed_room(text, frame)
    assert (reviewed["action"], reviewed["inference_ms"], reviewed["executed"]) == ("keep", 1100, False)
    assert reviewed["room_power_confirmation"] == {"target": "灯1", "before": False, "action": "turn_on"}
    assert reviewed["room_kelvin"] == {"before": 4000, "goal": 4000, "literal": "4000K"}
    assert all(q[0]["员工原话"] == text for q in scorer.option_votes.call_args.args[0])
    for choices in (None, [], {"其他灯": [4000]}, {"灯1": [4000, 4000]}, {"灯1": ["4000"]},
                    {"灯1": [True]}, {"灯1": [2650]}, {"灯1": []}):
        with pytest.raises(ValueError):
            parse(preview.ROOM_LAMP_GOALS_PREFIX, payload | {"lamp_kelvin_choices": choices})
        with pytest.raises(ValueError):
            wrapped(choices)


@pytest.mark.parametrize("raw", ["  打开阅读灯，并将色温调到3500K。  ", "阅读灯亮起来就好，想要３５００Ｋ。"])
def test_typed_kelvin_room_sends_both_wordings_to_model_without_legacy_command_parser(monkeypatch, raw):
    import home_room_selection as selection

    def unexpected(*args):
        pytest.fail("typed Kelvin observations must use the raw employee request")

    monkeypatch.setattr(selection, "lamp_setting", unexpected)
    monkeypatch.setattr(selection, "named_lamp_power_observation", unexpected)
    room = {"observed_at": "2026-12-14T01:00:00Z", "devices": [
        {"label": "灯1", "display_name": "阅读灯", "product_type": 3, "online": True,
         "state": {"power": True, "color_temperature_kelvin": 4000}}]}
    votes = iter(["灯1", "set", "set"])

    def choose(state, question, options):
        assert raw in state.values()
        value = next(votes)
        assert value in options
        return value, 2

    plan = selection.select_room_action(raw, room, choose, include_inventory=False, ground_kelvin=True,
                                        panel_purpose="operate", model_kelvin=True)
    assert plan["target"] == "灯1" and plan["action"] == "warmer"
    assert plan["room_kelvin"]["goal"] == 3500
    assert next(votes, None) is None


@pytest.mark.parametrize(("raw", "returned"), [
    ("打开阅读灯", "turn_on"), ("请关闭阅读灯。", "turn_off"),
    ("请把阅读灯的亮度设为60%", "brighten"), ("阅读灯亮度减去10个点。", "dim"),
])
def test_employee_lamp_catalog_scores_raw_request_for_power_and_brightness(monkeypatch, raw, returned):
    import home_room_selection as selection

    def unexpected(*_args):
        pytest.fail("Employee room consulted an old command-template helper")

    for helper in ("lamp_setting", "named_lamp_power_observation"):
        monkeypatch.setattr(selection, helper, unexpected)
    room = {"observed_at": "2026-12-14T01:00:00Z", "devices": [
        {"label": "灯1", "display_name": "阅读灯", "product_type": 3, "online": True,
         "state": {"power": returned != "turn_on", "brightness_percent": 40}},
    ]}
    choices = iter(["灯1", returned])

    def choose(state, question, options):
        assert state["用户原话"] == raw
        answer = next(choices)
        assert answer in options
        return answer, 2

    result = selection.select_room_action(raw, room, choose, include_inventory=False, model_kelvin=True,
                                          panel_purpose="operate")
    assert (result["target"], result["action"], result["inference_ms"]) == ("灯1", returned, 4)
    assert next(choices, None) is None
