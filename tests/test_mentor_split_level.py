"""The scope and role responses must stay separate and complete."""

import json
import runpy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ldm.mentor import nine_wire, pair_coverage, pair_review, split_level

TEXT = "筒灯设到30%，关射灯"
PROMPT = pair_review.PROMPT + pair_coverage.PAIR_CLARIFICATION
SCOPE = {"涉及设备": ["筒灯", "射灯"], "形式": "立即调整"}
ROLES = {"灯带1": "未提及", "筒灯": "设亮度", "灯带2": "未提及", "射灯": "关闭"}


def read(scope, roles):
    def complete(prompt, source, schema, limit):
        assert json.loads(source) == {"登记灯具": list(nine_wire.LAMPS), "原话": TEXT}
        fields = list(SCOPE) if prompt == split_level.SCOPE else list(nine_wire.LAMPS)
        assert schema["required"] == list(schema["properties"]) == fields
        assert schema["additionalProperties"] is False and limit == 148
        return {split_level.SCOPE: scope, split_level.ROLES: roles}[prompt]

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pair_review._original(TEXT, split_level.reader(pool, complete, TEXT), PROMPT)


def test_no_synthetic_padding_or_correction():
    assert read(json.dumps(SCOPE), json.dumps(ROLES)) == SCOPE | ROLES
    extra = dict(SCOPE, 涉及设备=["筒灯", "射灯", "窗帘"], 形式="不能并行执行")
    assert read(json.dumps(extra), json.dumps(ROLES)) == extra | ROLES


@pytest.mark.parametrize(
    "scope,roles",
    [
        ("{}", json.dumps(SCOPE | ROLES)),
        (json.dumps(SCOPE | {"射灯": "打开"}), json.dumps(ROLES)),
        (json.dumps(SCOPE), json.dumps(dict(ROLES, 形式="立即调整"))),
        (json.dumps(SCOPE), json.dumps({k: v for k, v in ROLES.items() if k != "灯带1"})),
        (json.dumps(SCOPE), json.dumps(dict(ROLES, 筒灯="调色"))),
        (json.dumps(dict(SCOPE, 涉及设备="筒灯")), json.dumps(ROLES)),
        (json.dumps(dict(SCOPE, 形式="建议")), json.dumps(ROLES)),
        ('{"涉及设备":[],"涉及设备":["筒灯","射灯"],"形式":"立即调整"}', json.dumps(ROLES)),
        (json.dumps(SCOPE), json.dumps(ROLES)[:-1] + ',"射灯":"关闭"}'),
        ("null", json.dumps(ROLES)),
        (json.dumps(SCOPE), "[]"),
    ],
)
def test_split_rejects_malformed_or_overlapping_fields(scope, roles):
    with pytest.raises(ValueError):
        read(scope, roles)


def test_no_other_sentence_or_question():
    with ThreadPoolExecutor(max_workers=1) as pool:

        def unexpected(*a):
            pytest.fail("unrelated question")

        assert split_level.reader(pool, unexpected, "关灯") is unexpected
        reader = split_level.reader(pool, unexpected, TEXT)
        for text, question in [(TEXT + "。", PROMPT), (TEXT, pair_review.PROMPT)]:
            with pytest.raises(ValueError, match="unexpected_split_question"):
                pair_review._original(text, reader, question)


def test_split_rejects_unexpected_source():
    root = Path(__file__).resolve().parents[1]
    transform = runpy.run_path(str(root / "scripts/build_mentor_native.py"))["_split_names"]
    source = (root / "src/ldm/mentor/pair_review.py").read_text("utf8")
    with pytest.raises(ValueError, match="missing_split_entry"):
        transform(source)
    prepared = source.replace("max_workers=6", "max_workers=7")
    with pytest.raises(ValueError, match="missing_split_entry"):
        transform(prepared + prepared)
    compile(transform(prepared), "split.py", "exec")
