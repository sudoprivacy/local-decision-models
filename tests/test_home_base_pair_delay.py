"""Only the explicitly delegated, locally verified delay can reach the synthetic display."""

import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from ldm.mentor import counted_client, pair_delay, web

KIT = "a" * 64
TEXT = "请十分钟以后才打开灯带1，灯带2不用调"


@pytest.mark.parametrize("veto", ["source", "alias", "unresolved", "neither"])
def test_reviewed_delay_keeps_both_scope_vetoes(monkeypatch, veto):
    from ldm.mentor import preview_extent, preview_source

    plan = {"步骤": [{"设备": "灯带1", "动作": "delay_on", "值": 600}], "保持原状": ["灯带2"]}
    monkeypatch.setattr(pair_delay, "resolve", lambda *a, **k: plan)
    seen = []

    def complete(prompt, text, *_):
        if prompt == preview_source._VERIFIED_DELAY_PROMPT + counted_client._SCOPE:
            assert json.loads(text)["原话"] == TEXT
            seen.append("source")
            scope = {"source": "全体或剩余", "unresolved": "暂缓"}.get(veto, "仅限点名")
            return json.dumps({"片段": "", "范围": scope})
        assert prompt == preview_extent._SCOPE + counted_client._SCOPE
        assert "灯带" not in text
        seen.append("alias")
        return json.dumps({"摘录": "无", "范围": "有其他" if veto == "alias" else "仅点名"})

    monkeypatch.setattr(counted_client.local_teacher, "_complete", complete)
    result = counted_client._delay_preview(TEXT, {"路径": "test", "总耗时毫秒": 3})
    assert sorted(seen) == ["alias", "source"]
    assert result["计划"] == (plan if veto == "neither" else None)
    assert result["结果"] == ("verified" if veto == "neither" else "unverified_lamp_scope")
    # A time-limited request with no verified handoff must still be withheld.
    ordinary = counted_client._scope_review(lambda prompt, *_: prompt)
    prompt = ordinary(preview_source._PROMPT, TEXT, {}, 64)
    assert prompt == preview_source._PROMPT + counted_client._SCOPE
    assert "条件、延时、转述" in prompt
    assert "条件、转述" in preview_source._VERIFIED_DELAY_PROMPT


@pytest.fixture
def wire(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_preview_wire as protocol

    monkeypatch.setattr(protocol, "os", SimpleNamespace(getuid=lambda: 42))
    return protocol


def test_handoff_kit_is_explicit_and_isolated(wire, tmp_path):
    from build_mentor_native import build

    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "mixed", office_channel_preview=KIT, office_counted_preview=KIT)
    with pytest.raises(ValueError, match="invalid_preview_digest"):
        build(tmp_path / "bad", office_channel_preview=True)
    for option in ("office_channel_preview", "office_counted_preview"):
        target = tmp_path / option
        build(target, **{option: KIT})
        with ZipFile(target) as archive:
            enabled = option == "office_channel_preview"
            assert ("mentor/pair_delay.py" in archive.namelist()) == enabled
            assert (b"allow_handoff=True" in archive.read("__main__.py")) == enabled


@pytest.mark.parametrize(
    "fault",
    [
        "disabled",
        "stop",
        "extra",
        "binding",
        "ok",
        "immediate",
        "wrong_time",
        "seconds",
        "role",
        "other",
        "location",
        "scope",
        "condition",
        "discussion",
        "missing_purpose",
        "contradictory_purpose",
        "contradiction",
        "no_condition_verdict",
        "teacher",
        "duplicate",
        "wrong_id",
    ],
)
def test_handoff_bound_to_original_message(wire, monkeypatch, fault):
    calls = []

    def exchange(path, request):
        wire.validate(request, KIT)
        assert request["text"] == TEXT
        goals = None if fault == "stop" else {"route": "mentor"}
        if fault == "extra":
            goals.update(steps=[])
        return dict(
            schema=wire.SCHEMA, binding="c" * 64 if fault == "binding" else wire.digest(request), goals=goals
        )

    def suggest(payload):
        calls.append("alias")
        assert payload["local_review"] is True
        assert "灯带" not in payload["instruction"] and "十分钟" not in payload["instruction"]
        first, second = payload["targets"]
        if fault == "teacher":
            raise OSError
        step = dict(target=first, action="delay_on", value=payload["values"][0])
        if fault == "immediate":
            step.update(action="on", value=None)
        return json.dumps(
            dict(
                request_id="stale" if fault == "wrong_id" else payload["request_id"],
                steps=[step],
                preserve=[second],
            )
        )

    def complete(system, text, schema, limit):
        if system == pair_delay._PURPOSE:
            assert json.loads(text) == {"原话": TEXT}
            assert schema["properties"]["类别"]["enum"] == ["实际", "讨论"]
            if fault == "missing_purpose":
                return "{}"
            if fault == "contradictory_purpose":
                return '{"类别":"讨论","类别":"实际"}'
            return json.dumps({"类别": "讨论" if fault == "discussion" else "实际"})
        assert json.loads(text) == {"原句": TEXT}
        if system == pair_delay._CONDITIONS:
            if fault == "condition":
                return json.dumps({"前提原文": "门还开着", "判断": "需核实"})
            if fault == "contradiction":
                return json.dumps({"前提原文": "门还开着", "判断": "无前提"})
            if fault == "no_condition_verdict":
                return "{}"
            return json.dumps({"前提原文": "无", "判断": "无前提"})
        answer = {"用途": "等待后执行", "等待时长": "十分钟", "灯带1": "延时打开", "灯带2": "保持"}
        if fault == "role":
            answer.update(灯带1="保持", 灯带2="延时打开")
        if fault == "wrong_time":
            answer["等待时长"] = "五分钟"
        if fault == "seconds":
            answer["等待时长"] = "十秒"
        if fault == "other":
            answer["用途"] = "停止"
        if fault == "duplicate":
            return json.dumps(answer)[:-1] + ', "用途":"等待后执行"}'
        return json.dumps(answer)

    def extent(text, result, *, complete):
        assert text == TEXT and result["计划"]
        return dict(result, 计划=None, 结果="unverified_lamp_scope") if fault == "scope" else result

    monkeypatch.setattr(wire, "exchange", exchange)
    monkeypatch.setattr(pair_delay, "projected", suggest)
    monkeypatch.setattr(counted_client.local_teacher, "_complete", complete)
    monkeypatch.setattr(counted_client.preview_extent, "check", extent)
    monkeypatch.setattr(pair_delay.preview_checks, "_place", lambda *_: fault != "location")
    monkeypatch.setattr(counted_client, "limitation", lambda *_, **kwargs: "unverified_plan")
    r = counted_client.preview(TEXT, KIT, allow_handoff=fault != "disabled")
    assert r["实物写入"] is r["云端调用"] is False
    assert calls == ([] if fault in {"disabled", "stop", "extra", "binding"} else ["alias"])
    if fault == "ok":
        assert r["计划"] == {
            "步骤": [{"设备": "灯带1", "动作": "delay_on", "值": 600}],
            "保持原状": ["灯带2"],
        }
        assert "600 秒后打开灯带1，灯带2保持不变。" in web.render(r)
    else:
        assert r["计划"] is None
        if fault == "discussion":
            assert r["结果"] == "unverified_request"
            assert "没有确认你要我安排延时操作" in web.render(r)


@pytest.mark.parametrize(
    "extract,verdict,ok",
    [
        ("无", "无前提", True),
        ("等两分钟", "无前提", False),
        ("先问过我", "需核实", False),
        ("无", "需核实", False),
        ("", "无前提", False),
    ],
)
def test_condition_review_does_not_discard_a_conflicting_excerpt(extract, verdict, ok):
    text = "壁灯别动，等两分钟开台灯"

    def check(prompt, source, schema, limit):
        assert prompt == pair_delay._CONDITIONS and json.loads(source) == {"原句": text}
        assert set(schema["required"]) == {"判断", "前提原文"} and schema["additionalProperties"] is False
        return json.dumps({"前提原文": extract, "判断": verdict})

    assert pair_delay._unconditional(text, check) is ok


@pytest.mark.parametrize(
    "phrase", ["明天", "20%", "10分钟又10分钟", "现在", "过10秒再等5秒", "半小时", "0秒"]
)
def test_no_single_duration_never_enters_delay_planner(phrase):
    def unexpected(*args, **kwargs):
        pytest.fail("unsupported literal must not be sent to mentor")

    text = phrase + "打开灯带1，灯带2保持不变"
    try:
        result = pair_delay.resolve(text, complete=unexpected, suggest=unexpected)
    except pair_delay.preview.Rejected:
        return
    assert result is None


@pytest.mark.parametrize(
    "phrase,wait,seconds", [("一分钟", "一分钟", 60), ("半分钟", "半分钟", 30), ("15秒", "15秒", 15)]
)
def test_review_compares_original_and_alias_delays(monkeypatch, phrase, wait, seconds):
    source = f"灯带1保持，{phrase}后关掉灯带2"

    def answer(prompt, text, schema, limit):
        if prompt == pair_delay._PURPOSE:
            assert json.loads(text) == {"原话": source}
            return json.dumps({"类别": "实际"})
        if prompt == pair_delay._CONDITIONS:
            return json.dumps({"前提原文": "无", "判断": "无前提"})
        if prompt == pair_delay._TASK:
            assert json.loads(text) == {"原句": source}
            assert schema["properties"]["等待时长"]["enum"] == [wait, "无"]
            return json.dumps({"用途": "等待后执行", "等待时长": wait, "灯带2": "延时关闭", "灯带1": "保持"})
        assert prompt.endswith(pair_delay._TIME)
        assert "灯带" not in text and "灯A" in text and "灯B" in text and "时长X秒" in text
        return json.dumps(
            {
                "最终要求": "仍需执行",
                "执行时点": "仅一次未来动作",
                "时长用途": "等待后执行",
                "灯A": "保持不变",
                "灯B": "延时关闭",
            }
        )

    monkeypatch.setattr(pair_delay.preview_checks, "_place", lambda *_: True)
    monkeypatch.setattr(pair_delay.local_teacher, "_complete", answer)
    assert pair_delay.resolve(source, complete=answer, suggest=pair_delay.projected) == {
        "步骤": [{"动作": "delay_off", "值": seconds, "设备": "灯带2"}],
        "保持原状": ["灯带1"],
    }


def test_default_teacher_does_not_use_the_new_prompt(monkeypatch):
    def check(prompt, *args):
        assert prompt == pair_delay.local_teacher.ROLE_PROMPT + pair_delay.local_teacher._TIME_PROMPT
        raise ValueError("checked")

    monkeypatch.setattr(pair_delay.local_teacher, "_complete", check)
    with pytest.raises(ValueError, match="checked"):
        pair_delay.local_teacher.review_targets(
            dict(targets=["灯G", "灯Z"], values=["时长T"], instruction="时长T后开灯G，灯Z保持")
        )
