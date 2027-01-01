"""Verify the isolated mention study end to end without a network or physical device."""

import ast
import runpy
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


def test_only_the_role_prompt_changes(tmp_path):
    build = runpy.run_path(str(SCRIPTS / "build_mentor_native.py"))["build"]
    candidate = tmp_path / "mentions.pyz"
    reference = tmp_path / "base.pyz"
    pin = build(candidate, mention_keep_review=True)
    assert pin == build(tmp_path / "repeat.pyz", mention_keep_review=True)
    assert pin != build(reference, instruction_keep_review=True)
    for flag in ["keep_review", "instruction_keep_review", "office_preview", "contrast_keep_review"]:
        with pytest.raises(ValueError, match="multiple_studies"):
            build(tmp_path / "other.pyz", mention_keep_review=True, **{flag: True})
    expected = tomllib.loads((SCRIPTS / "mentor_keep_mentions.toml").read_text(encoding="utf8"))
    with zipfile.ZipFile(candidate) as new, zipfile.ZipFile(reference) as old:
        assert new.namelist() == old.namelist()
        change = "mentor/pair_instruction.py"
        assert [k for k in old.namelist() if new.read(k) != old.read(k)] == [change]
        before, after = (ast.parse(f.read(change)) for f in [old, new])
        for tree in before, after:
            (field,) = [
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "ROLES" for t in node.targets)
            ]
            assert (ast.literal_eval(field.value) == expected["ROLES"]) == (tree is after)
            field.value = ast.Constant(None)
        assert ast.dump(before) == ast.dump(after)


def test_real_archive_requires_preserve_and_checks_every_mention(tmp_path):
    build = runpy.run_path(str(SCRIPTS / "build_mentor_native.py"))["build"]
    worker = tmp_path / "mentions.pyz"
    build(worker, mention_keep_review=True)
    check = """
import json, sys
sys.path.insert(0, sys.argv[1])
from mentor import nine_wire as nine, pair_instruction as pair, pair_coverage as coverage, pair_review, power_review

def score(schema, frame, text):
    assert schema == 'request.purpose' and frame == {}
    return dict(model=nine.MODEL, mode='advice', executed=False, inference_ms=1, purpose='operate')

def alias(payload):
    a, b = payload['targets']
    return json.dumps(dict(request_id=payload['request_id'],
                           steps=[dict(target=a, action='on', value=None)], preserve=[b]))

def complete(prompt, source, schema, limit):
    assert json.loads(source)['原话'] == text
    if prompt == pair.ROLES:
        assert list(schema['properties']) == ['涉及设备', *nine.LAMPS]
        fields = dict.fromkeys(nine.LAMPS, '未提及')
        fields.update({'灯带1':'打开', '筒灯': '保持', '涉及设备':['灯带1','筒灯']})
        fields.update(override)
        return json.dumps(fields)
    if prompt == pair.WHEN:
        return json.dumps({'用户目的':'交办','时机':'没有限制','任务范围':'普通开关或亮度'})
    if prompt == power_review.SCOPE_REVIEW:
        return json.dumps({'地点':'默认'})
    if prompt == pair_review.ORDER_PROMPT:
        return json.dumps({'时序判断':'没有时序词'})
    if prompt == coverage.SPEECH:
        return json.dumps({'类别':'委托'})
    assert prompt == coverage.PROMPT
    return json.dumps({'类别':coverage.KEEP})

text='灯带1请打开，先别动筒灯'
for override in [{}, {'筒灯':'未提及'}, {'筒灯':'不明'}, {'筒灯':'关闭'}, {'射灯':'保持'},
                 {'涉及设备':['灯带1']}, {'涉及设备':['灯带1','筒灯','台扇']},
                 {'涉及设备':['灯带1','灯带1','筒灯']}]:
    result=pair.evaluate_complete(text, score=score, complete=complete, roles=alias)
    assert ('goals' in result) == (not override)
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", check, str(worker)], check=True, timeout=20)
