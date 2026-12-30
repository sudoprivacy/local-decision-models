"""Local trial transport and zip packaging. No real server or hardware."""

import json
import socket
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ldm.mentor import nine_wire

KIT = "3" * 64
TEXT = "打开灯带1，灯带2不动"
GOALS = [["灯带1", "on", None], ["灯带2", "preserve", None]]


@pytest.fixture
def wire(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_preview_wire

    return home_base_preview_wire


def test_preview_worker_one_request(wire, monkeypatch):
    import home_base_preview_worker as worker

    monkeypatch.setattr(wire, "check_peer", lambda c: None)
    req = wire.packet(TEXT, KIT)
    server, client = socket.socketpair()
    with server, client:
        client.settimeout(2)
        wire.send(client, req)
        worker.handle(server, KIT, wire.fixture(nine_wire.LAMPS), lambda text, names: GOALS)
        answer = wire.receive(client)
        assert wire.unpack(req, answer) == GOALS
        with pytest.raises(ValueError):
            wire.unpack(wire.packet(TEXT, KIT), answer)
        with pytest.raises(ValueError):
            wire.unpack(req, answer | {"executed": True})


@pytest.mark.parametrize(
    "extra", [{"kit": "f" * 64}, {"actor": "x"}, {"room": {}}, {"text": "<|x|>"}, {"text": "x\n"}, {"id": 0}]
)
def test_only_pinned_fixture_messages(wire, extra):
    with pytest.raises(ValueError):
        wire.validate(wire.packet(TEXT, KIT) | extra, KIT)


@pytest.mark.parametrize("line", [b"{}\n{}\n", b'{"kit":1,"kit":2}\n', b"{}", b"x" * 8200 + b"\n"])
def test_no_ambiguous_frames(wire, line):
    left, right = socket.socketpair()
    with left, right:
        left.sendall(line)
        left.shutdown(socket.SHUT_WR)
        with pytest.raises(ValueError):
            wire.receive(right)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        GOALS[:1],
        GOALS[:1] * 2,
        GOALS + GOALS,
        [["灯带1", "bright", True], GOALS[1]],
        [["灯带1", "on", 1], GOALS[1]],
        [["筒灯", "off", None], GOALS[1]],
        [["灯带1", "bright", 10], ["灯带2", "bright", 60]],
    ],
)
def test_malformed_goals_are_never_reviewed(wire, bad):
    result = wire.reviewed(
        TEXT,
        wire.fixture(nine_wire.LAMPS),
        lambda *_: bad,
        lambda *_: pytest.fail("unexpected teacher"),
        lambda: None,
    )
    assert result["计划"] is None and result["实物写入"] is False


@pytest.mark.parametrize("fault", ["offline", "wrong_turn", "one_target", "disagree", "ok"])
def test_counted_client_never_retries_or_changes_the_actor(wire, monkeypatch, fault):
    from ldm.mentor import counted_client as client

    calls = []
    monkeypatch.setattr(wire, "os", SimpleNamespace(getuid=lambda: 42))

    def exchange(path, request):
        calls.append("model")
        wire.validate(request, KIT)
        assert request["text"] == TEXT
        if fault == "offline":
            raise ConnectionRefusedError
        key = wire.digest(request) if fault != "wrong_turn" else "e" * 64
        return dict(binding=key, schema=wire.SCHEMA, goals=GOALS)

    def review(_system, source, *_):
        calls.append("review")
        assert json.loads(source) == {"本房灯名": ["灯带1", "灯带2"], "用户原话": TEXT}
        return json.dumps(
            {
                "用途": "操作",
                "范围": "本房两灯",
                "约束": "独立",
                "本次立即操作的灯": "灯带1",
                "灯带1": "关闭" if fault == "disagree" else "打开",
                "灯带2": "保留",
            }
        )

    def veto(text, verdict, **_):
        calls.append("context")
        return verdict

    monkeypatch.setattr(wire, "exchange", exchange)
    monkeypatch.setattr(client, "limitation", lambda *a, **kw: None)
    monkeypatch.setattr(client.local_teacher, "_complete", review)
    monkeypatch.setattr(client.preview_extent, "check", veto)
    monkeypatch.setattr(client.preview_context, "check", veto)
    if fault == "one_target":
        assert client.preview("请开筒灯", KIT) is None and calls == []
        return
    reply = client.preview(TEXT, KIT)
    assert bool(reply["计划"]) == (fault == "ok")
    assert reply["云端调用"] is False and reply["实物写入"] is False
    assert calls == ["model"] + ([] if fault in ("wrong_turn", "offline") else ["review"]) + (
        ["context", "context"] if fault == "ok" else []
    )


def test_one_variant_pins_preview_only(tmp_path, wire):
    from build_mentor_native import build

    with pytest.raises(ValueError):
        build(tmp_path / "bad", office_counted_preview="kit")
    with pytest.raises(ValueError):
        build(tmp_path / "either", office_counted_preview=KIT, office_preview=True)
    build(tmp_path / "old", office_extent_preview=True)
    build(tmp_path / "new", office_counted_preview=KIT)
    with zipfile.ZipFile(tmp_path / "old") as old, zipfile.ZipFile(tmp_path / "new") as new:
        for name in old.namelist():
            if name == "mentor/office_preview.py":
                old_source = old.read(name)
                before = old_source.split(b"def synthetic_response(", 1)[0]
                assert new.read(name).startswith(before)
                assert (
                    new.read(name).split(b"def _response(", 1)[1] == old_source.split(b"def _response(", 1)[1]
                )
            elif name != "__main__.py":
                assert old.read(name) == new.read(name)
        assert KIT.encode() in new.read("__main__.py")
        assert b"pair_planner=pair" in new.read("__main__.py")
        assert "home_base_pair_levels.py" in new.namelist()
        assert "home_base_pair_levels.py" not in old.namelist()
        assert not any("torch" in p or p.endswith(".safetensors") for p in new.namelist())


@pytest.mark.parametrize(
    "limit,expected",
    [
        ("时机", "unverified_plan"),
        ("位置", "unknown_location"),
        ("附加", "extra_effect"),
        ("设备", "extra_effect"),
        ("不明", "uncertain_keep"),
        ("非操作", "unverified_plan"),
        ("无效", "local_review_failed"),
        ("一般", "verified"),
    ],
)
def test_extra_review_can_only_remove_a_plan(monkeypatch, limit, expected):
    from ldm.mentor import counted_client as client

    monkeypatch.setattr(client.preview_checks, "_place", lambda *_: limit != "位置")
    monkeypatch.setattr(client.preview_extent, "named_only", lambda *a, **kw: True)

    def complete(prompt, raw, *_):
        assert json.loads(raw) == {"原话": TEXT}
        labels = {
            client._SPEECH: "讨论" if limit == "非操作" else "实际",
            client.preview_levels.WHEN: "有要求" if limit == "时机" else "不限",
            client.preview_levels.METHOD: "特殊效果" if limit == "附加" else "普通调整",
            client._AMBIGUITY: "待问" if limit == "不明" else "明确",
            client.preview_checks.PROMPTS["PROMPT"]: client.pair_coverage.OTHER
            if limit == "设备"
            else client.pair_coverage.POWER,
        }
        return json.dumps({"类别": labels[prompt]}) if limit != "无效" else "{}"

    packet = {"计划": {"步骤": [1, 2]}, "路径": "test", "结果": "verified"}
    result = client.assess(TEXT, packet, complete)
    assert result["结果"] == expected
    assert result["计划"] == (packet["计划"] if expected == "verified" else None)
    assert client.assess(TEXT, packet | {"计划": None, "结果": "unverified_plan"}, complete)["计划"] is None


def test_transition_speed_is_checked_without_proposal(monkeypatch):
    from ldm.mentor import counted_client as client

    text = "把阅读灯亮度慢慢调到一半，吸顶灯不变"

    monkeypatch.setattr(client.preview_checks, "_place", lambda *_: True)
    monkeypatch.setattr(client.preview_extent, "named_only", lambda *a, **kw: True)

    def complete(prompt, source, schema, *_):
        assert json.loads(source) == {"原话": text}
        return json.dumps(
            {
                "类别": "特殊效果"
                if prompt == client.preview_levels.METHOD
                else schema["properties"]["类别"]["enum"][0]
            }
        )

    result = client.assess(
        text, {"计划": {"步骤": [1]}, "路径": "test", "结果": "verified", "调光前需开灯": "阅读灯"}, complete
    )
    assert result["计划"] is None and result["结果"] == "extra_effect" and "调光前需开灯" not in result
    monkeypatch.setattr(client.preview_extent, "named_only", lambda *a, **kw: False)
    declined = client.assess(text, {"计划": None, "路径": "test", "结果": "unverified_plan"}, complete)
    assert declined["结果"] == "unverified_lamp_scope" and declined["计划"] is None


@pytest.mark.parametrize("text,changed", [(TEXT, False), ("筒灯调到40%，射灯关掉", True)])
def test_level_prompt_is_versioned_and_changes_only_the_count_question(wire, text, changed):
    import home_base_counted_pair as pair
    import home_base_scope_prompt_replay as study

    room = wire.fixture(nine_wire.LAMPS)
    old = pair.questions(room, text)
    new = pair.questions(room, text, arm="level_counts")
    assert old[1:] == new[1:]
    assert (old[0] != new[0]) == changed
    assert old[0]["state"] == new[0]["state"] and old[0]["codes"] == new[0]["codes"]
    assert pair.binding(room, text) != pair.LevelCounts.binding(room, text)
    with pytest.raises(ValueError, match="invalid_counted_arm"):
        pair.questions(room, text, arm="focus")

    def score(queries):
        assert len(queries) == len(new) == 4
        return [[1.0] + [0.0] * (len(q["codes"]) - 1) for q in new], 2

    trace = study.probe(room, text, "level_counts", score)
    with pytest.raises(ValueError, match="wrong_scope_experiment"):
        pair.archived(room, text, trace)
    replay = pair.archived(room, text, trace, arm="level_counts")
    assert pair.LevelCounts.score_turn(room, text, replay)[0] == new


def test_worker_rejects_a_relabelled_old_plan(wire):
    import home_base_counted_pair as pair
    import home_base_counted_preview as adapter
    import home_base_scope_trial as trial

    from ldm import home_base as h
    from ldm.home_base_yeelight import _proposal

    room = adapter.ROOM
    old = _proposal(
        room,
        TEXT,
        h.Decision("write", (("灯带1", "on"),), ("灯带2",)),
        2,
        (),
        pair.VERSION,
        pair.binding(room, TEXT),
    )
    result = dict(trial=trial.LEVEL_TRIAL, plan=old, scope_checked=True, revision_checked=False)
    with pytest.raises(ValueError):
        adapter.propose(TEXT, ["灯带1", "灯带2"], lambda _: result, level_counts=True)
    old["schema"] = pair.LevelCounts.VERSION
    with pytest.raises(ValueError):
        adapter.propose(TEXT, ["灯带1", "灯带2"], lambda _: result, level_counts=True)
    old["request_binding"] = pair.LevelCounts.binding(room, TEXT)
    assert adapter.propose(TEXT, ["灯带1", "灯带2"], lambda _: result, level_counts=True) == GOALS
    with pytest.raises(ValueError):
        adapter.propose(TEXT, ["灯带1", "灯带2"], lambda _: result)


@pytest.mark.parametrize("place", [True, False, None])
@pytest.mark.parametrize("preserve", [True, False])
def test_keep_single_does_not_hide_a_different_room(monkeypatch, place, preserve):
    from ldm.mentor import counted_client as client

    monkeypatch.setattr(client.preview_checks, "_place", lambda *_: place)
    monkeypatch.setattr(client.local_teacher, "_complete", lambda *_: '{"类别":"保持"}')
    original = {
        "计划": {"步骤": [{"动作": "keep"}], "保持原状": []},
        "路径": "test",
        "结果": "verified",
        "总耗时毫秒": 1,
    }
    if preserve:
        original["计划"] = {"步骤": [], "保持原状": ["灯带1"]}
    answer = client.single_location("隔壁灯带1不用动", original)
    assert (answer["计划"] is not None) == (place is True)
    assert original["计划"] and original["结果"] == "verified"
    declined = original | {"计划": None}
    assert client.single_location(TEXT, declined) is declined


@pytest.mark.parametrize("keep_step", [True, False])
@pytest.mark.parametrize(
    "reply,code",
    [
        ('{"类别":"保持"}', "verified"),
        ('{"类别":"其他"}', "unverified_keep"),
        ('{"类别":"保持","类别":"其他"}', "local_review_failed"),
        ('{"类别":"保持","步骤":[]}', "local_review_failed"),
        ('{"类别":"撤销"}', "local_review_failed"),
        ("{}", "local_review_failed"),
    ],
)
def test_single_keep_requires_positive_request(monkeypatch, keep_step, reply, code):
    from ldm.mentor import counted_client as client

    text = "先开射灯，算了，什么也别安排"
    seen = []

    def complete(prompt, source, schema, limit):
        assert prompt == client._SINGLE_HOLD
        assert json.loads(source) == {"原话": text}
        assert schema["properties"]["类别"]["enum"] == ["保持", "其他"]
        seen.append(text)
        return reply

    monkeypatch.setattr(client.local_teacher, "_complete", complete)
    monkeypatch.setattr(client.preview_checks, "_place", lambda *_: True)
    plan = {"步骤": [{"动作": "keep"}], "保持原状": []} if keep_step else {"步骤": [], "保持原状": ["射灯"]}
    result = {"计划": plan, "路径": "test", "结果": "verified", "总耗时毫秒": 1}
    got = client.single_location(text, result)
    assert got["结果"] == code and got["计划"] == (plan if code == "verified" else None)
    assert seen == [text] and result["计划"] == plan
    for action in ["on", "off", "bright", "read"]:
        other = result | {"计划": {"步骤": [{"动作": action}], "保持原状": []}}
        assert client.single_location(text, other) is other
    assert seen == [text]


def test_unsupported_two_levels_stop_without_becoming_a_transport_error(wire):
    import home_base_counted_pair as pair
    import home_base_counted_preview as adapter
    import home_base_scope_trial as trial

    from ldm import home_base as h
    from ldm.home_base_yeelight import _proposal

    room = adapter.ROOM
    text = "灯带1调到50%，射灯也改成50%。"
    plan = _proposal(
        room,
        text,
        h.Decision("write", (("灯带1", "brightness:50"), ("射灯", "brightness:50")), ()),
        1,
        (),
        pair.LevelCounts.VERSION,
        pair.LevelCounts.binding(room, text),
    )
    result = dict(trial=trial.LEVEL_TRIAL, plan=plan, scope_checked=True, revision_checked=True)
    assert adapter.propose(text, ["灯带1", "射灯"], lambda _: result, level_counts=True) is None


@pytest.mark.parametrize("notation", ["41%", "41％"])
def test_level_review_does_not_rewrite_the_teacher_output(wire, notation):
    import home_base_pair_inventory as old
    import home_base_pair_levels as levels
    import home_base_pair_shadow as archive
    from home_base_pair_methods import reviewer
    from home_base_pair_verdict import digest

    text = f"关闭筒灯，射灯请开到{notation}。"
    names = ("筒灯", "射灯")
    orig = old.question(text, names)
    candidate = reviewer(levels.VERSION)
    new = candidate.question(text, names)
    assert new[0] != orig[0] and new[1:] == orig[1:]
    assert candidate.question(TEXT, ("灯带1", "灯带2")) == old.question(TEXT, ("灯带1", "灯带2"))
    assert candidate.parse is old.parse
    answer = {
        "用途": "操作",
        "范围": "本房两灯",
        "约束": "独立",
        "本次立即操作的灯": "两盏都操作",
        "筒灯": "关闭",
        "射灯": "亮度41%",
    }
    raw = json.dumps(answer)
    wanted = {"筒灯": {"op": "off", "value": None}, "射灯": {"op": "bright", "value": 41}}
    assert candidate.parse(text, names, raw) == wanted
    for incorrect in (
        {"射灯": "打开"},
        {"用途": "停"},
        {"范围": "其他"},
        {"约束": "受限"},
        {"本次立即操作的灯": "射灯"},
    ):
        assert candidate.parse(text, names, json.dumps(answer | incorrect)) is None
    with pytest.raises(ValueError):
        candidate.parse(text, names, json.dumps(answer | {"射灯": "亮度42%"}))
    with pytest.raises(ValueError, match="wrong_shadow_question"):
        archive.archive(text, "a" * 32, digest(orig), raw, 1, version=levels.VERSION)
    row = archive.archive(text, "a" * 32, digest(new), raw, 1, version=levels.VERSION)
    assert archive.opinion(text, names, row["request"], row["reply"]) == wanted


@pytest.mark.parametrize("expanded", ["named", "masked", "neither"])
def test_distinct_scope_views_still_veto_independently(expanded):
    from ldm.mentor import counted_client as client

    prompts = set()

    def complete(prompt, raw, *_):
        prompts.add(prompt)
        data = json.loads(raw)
        if prompt == client.preview_source._PROMPT + client._SCOPE:
            assert data["原话"] == TEXT
            return json.dumps({"片段": "", "范围": "暂缓" if expanded == "named" else "仅限点名"})
        assert prompt == client.preview_extent._SCOPE + client._SCOPE
        assert "甲灯" in data["原句"] and "乙灯" in data["原句"] and "灯带" not in data["原句"]
        return json.dumps({"摘录": "无", "范围": "有其他" if expanded == "masked" else "仅点名"})

    plan = {"步骤": [{"设备": "灯带1", "动作": "on", "值": None}], "保持原状": ["灯带2"]}
    result = {"计划": plan, "结果": "verified", "路径": "test", "总耗时毫秒": 2}
    checked = client.preview_extent.check(TEXT, result, complete=client._scope_review(complete))
    assert len(prompts) == 2
    assert checked["计划"] == (plan if expanded == "neither" else None)
    assert checked["结果"] == ("verified" if expanded == "neither" else "unverified_lamp_scope")
    assert result["计划"] == plan
