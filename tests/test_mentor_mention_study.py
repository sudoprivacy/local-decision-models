"""Prompt variants never change the validator or the employee decision path."""

import ast
import runpy
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILDER = runpy.run_path(str(ROOT / "scripts/build_mentor_native.py"))


def program(content):
    tree = ast.parse(content)
    labels = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            key = node.targets[0].id
            assert key in ("SCOPE", "ROLES") and key not in labels
            text = ast.literal_eval(node.value)
            assert type(text) is str and text.strip()
            labels[key] = text
            node.value = ast.Constant(key)
    assert set(labels) == {"SCOPE", "ROLES"}
    return ast.dump(tree), labels


@pytest.mark.parametrize("choice", ["roles", "inventory", "unclear"])
def test_reproducible_source_only_change(tmp_path, choice):
    build = BUILDER["build"]
    first, other = tmp_path / "first.pyz", tmp_path / "other.pyz"
    build(first, split_names_study=True)
    pin = build(other, mention_study=choice)
    assert build(tmp_path / "again.pyz", mention_study=choice) == pin
    with ZipFile(first) as a, ZipFile(other) as b:
        assert a.namelist() == b.namelist()
        assert [k for k in a.namelist() if a.read(k) != b.read(k)] == ["mentor/split_level.py"]
        before, p0 = program(a.read("mentor/split_level.py"))
        after, p1 = program(b.read("mentor/split_level.py"))
        assert before == after
        assert p0["ROLES"] != p1["ROLES"]
        assert (p0["SCOPE"] == p1["SCOPE"]) is (choice == "roles")
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "not-built.pyz", split_names_study=True, mention_study=choice)


@pytest.mark.parametrize("choice", ["", "unknown", False, True, 1])
def test_unknown_options_are_not_silent_fallbacks(tmp_path, choice):
    dest = tmp_path / "refused.pyz"
    with pytest.raises(ValueError, match="invalid_mention_study"):
        BUILDER["build"](dest, mention_study=choice)
    assert not dest.exists()
