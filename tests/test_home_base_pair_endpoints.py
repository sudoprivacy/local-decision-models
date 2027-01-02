"""Verify the local reviewer sees its choices without disclosing a proposed answer."""

import json
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def endpoints(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_endpoints as compare

    return compare


@pytest.mark.parametrize("view", ["raw", "alias", "extent"])
def test_endpoint_roles_keep_original_schema_and_source(endpoints, view):
    source = "原话不用改。"
    if view == "extent":
        label = "类别"
        prompt = endpoints.pair_coverage.PROMPT
        choices = ["开关", "保留", "百分比", "其他"]
    elif view == "raw":
        label = "台灯"
        prompt = endpoints.keep_framing.PROMPT
        choices = ["打开", "关闭", "未提及", "保持", "设亮度", "不明"]
    else:
        label = "灯A"
        prompt = endpoints.local_teacher.ROLE_PROMPT
        choices = list(endpoints.local_teacher.ROLES)
    schema = dict(properties={label: dict(type="string", enum=choices)}, required=[label])
    snapshot = deepcopy(schema)

    def complete(question, text, actual, limit):
        assert text == source and limit == 64
        options = actual["properties"][label]["enum"]
        assert json.loads(question.splitlines()[-1]) == {label: options}
        assert options != choices and len(options) == len(set(options)) == len(choices)
        return json.dumps({label: options[index]})

    for index, value in enumerate(choices):
        answer = endpoints._translate(complete, prompt, source, schema, 64)
        assert json.loads(answer) == {label: value}
        assert schema == snapshot


@pytest.mark.parametrize(
    "role",
    [
        "{}",
        "[]",
        '{"类别":"开关"}',
        '{"类别":"两项","类别":"一项"}',
        '{"类别":"两项","多余":1}',
        '{"类别":1}',
    ],
)
def test_cannot_smuggle_old_or_malformed_roles(endpoints, role):
    def ask(*args):
        return endpoints._translate(lambda *_: role, *args)

    with pytest.raises(ValueError):
        endpoints.pair_coverage.classify("两盏灯都关上", ask)


def test_all_other_checks_are_passed_through(endpoints):
    def complete(prompt, text, schema, limit):
        assert prompt == endpoints.pair_coverage.SPEECH
        assert "原句" in text and limit == 32
        assert schema["properties"]["类别"]["enum"] == ["示例", "请求"]
        return '{"类别":"示例"}'

    assert (
        endpoints.pair_coverage.direct_speech("原句", lambda *args: endpoints._translate(complete, *args))
        is False
    )


def test_both_views_can_agree_without_receiving_a_plan(endpoints, monkeypatch):
    teacher = endpoints.local_teacher
    seen = []

    def capture(data, *, room_name, catalog, complete, score, roles):
        assert data == {} and catalog == ("甲灯", "乙灯") and room_name == "实验室"
        return json.loads(
            roles(
                dict(
                    request_id="fixture",
                    instruction="开甲灯，乙灯照旧",
                    targets=["甲灯", "乙灯"],
                    values=[],
                    local_review=True,
                )
            )
        )

    def infer(question, text, schema, limit):
        seen.append(text)
        assert "甲灯" not in text and "乙灯" not in text
        assert schema["required"] == ["灯A", "灯B"]
        return '{"灯A":"点亮","灯B":"照旧"}'

    monkeypatch.setattr(endpoints.place, "evaluate", capture)
    monkeypatch.setattr(teacher, "_complete", lambda *_: pytest.fail("unexpected_default_transport"))
    plan = endpoints.evaluate({}, room_name="实验室", catalog=("甲灯", "乙灯"), complete=infer)
    assert seen == ["开灯A，灯B照旧"]
    assert plan["preserve"] == ["乙灯"]
    assert plan["steps"] == [dict(target="甲灯", action="on", value=None)]
