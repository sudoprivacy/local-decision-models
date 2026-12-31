"""Test the packaged categorical prompt comparison without model or field access."""

import ast
import json
import runpy
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest


@pytest.mark.parametrize("variant", ["intent", "contrast"])
def test_intent_study_is_separate_and_preserves_all_non_prompt_checks(tmp_path, variant):
    scripts = Path(__file__).parents[1] / "scripts"
    build = runpy.run_path(str(scripts / "build_mentor_native.py"))["build"]
    prompts = tomllib.loads((scripts / f"mentor_keep_{variant}.toml").read_text(encoding="utf8"))
    worker, control = tmp_path / f"{variant}.pyz", tmp_path / "reference.pyz"
    options = {f"{variant}_keep_review": True}
    pin = build(worker, **options)
    assert pin == build(tmp_path / "repeat.pyz", **options)
    assert pin != build(control, keep_review=True)
    other = "intent_keep_review" if variant == "contrast" else "contrast_keep_review"
    for field in ("keep_review", "compact_keep_review", "office_preview", "state_study", other):
        with pytest.raises(ValueError, match="multiple_studies"):
            build(tmp_path / "other.pyz", **options, **{field: True})
    with zipfile.ZipFile(worker) as new, zipfile.ZipFile(control) as old:
        assert set(new.namelist()) == set(old.namelist())
        assert {k for k in old.namelist() if new.read(k) != old.read(k)} == {
            "mentor/pair_coverage.py",
            "mentor/pair_review.py",
        }
        assert prompts["SPEECH"] in new.read("mentor/pair_coverage.py").decode()
        assert prompts["ORDER_PROMPT"] in new.read("mentor/pair_review.py").decode()
    # Import from the actual artifact, without importing this tree's ldm modules.
    code = """
import json,sys
sys.path.insert(0,sys.argv[1])
from mentor import pair_coverage as coverage,pair_review
text="请读一下这个例子"
def reply(prompt,source,schema,limit):
    assert json.loads(source)=={"原话":text}
    field,=schema['required']
    choices=schema['properties'][field]['enum']
    if field=="类别":
        assert prompt==coverage.SPEECH and choices==["引用咨询","取消","状态陈述","委托"]
    else:
        assert field=="时序判断" and prompt==pair_review.ORDER_PROMPT
        assert choices==["没有时序词","明确时序词"]
    return json.dumps({field:choice})
for choice in ["引用咨询","取消","状态陈述","委托"]:
    assert coverage.direct_speech(text,reply) is (choice=="委托")
for choice in ["没有时序词","明确时序词"]:
    assert pair_review._parallel(text,reply) is (choice=="没有时序词")
for choice in ["请求",None,True]:
    try:
        coverage.direct_speech(text,reply)
    except ValueError:
        continue
    raise AssertionError('unknown response must not be accepted')
print(json.dumps({"checked":True}))
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(worker)], check=True, capture_output=True, timeout=12
    )
    assert json.loads(proc.stdout) == {"checked": True} and not proc.stderr


def test_contrast_and_intent_use_identical_code_and_answer_choices(tmp_path):
    scripts = Path(__file__).parents[1] / "scripts"
    build = runpy.run_path(str(scripts / "build_mentor_native.py"))["build"]
    fields = {"mentor/pair_coverage.py": "SPEECH", "mentor/pair_review.py": "ORDER_PROMPT"}

    def extract(variant):
        path = tmp_path / f"{variant}.pyz"
        build(path, **{f"{variant}_keep_review": True})
        with zipfile.ZipFile(path) as package:
            files = {name: package.read(name) for name in package.namelist()}
        prompts = {}
        for module, field in fields.items():
            tree = ast.parse(files[module])
            (assignment,) = [
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == field for target in node.targets)
            ]
            prompts[field] = ast.literal_eval(assignment.value)
            assignment.value = ast.Constant(value="")
            files[module] = ast.dump(tree)
        return files, prompts

    previous, original = extract("intent")
    current, revised = extract("contrast")
    assert previous == current
    assert all(original[field] != revised[field] for field in fields.values())
