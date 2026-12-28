"""Exercise the joint planner through a built synthetic worker with model doubles."""

import importlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor import preview_joint as joint
from ldm.mentor.privacy import Rejected

ROOT = Path(__file__).resolve().parents[1]
TEXT = "把筒灯调到35%亮度，灯带2照旧"


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    folder = tmp_path_factory.mktemp("joint")
    paths = {}
    for name, flag in (("level", "--preview-level-study"), ("joint", "--office-joint-preview")):
        paths[name] = folder / f"{name}.pyz"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "scripts/build_mentor_native.py"),
                flag,
                str(paths[name]),
            ],
            check=True,
            capture_output=True,
        )
    return paths


def test_only_the_synthetic_planner_changes(bundles):
    with ZipFile(bundles["level"]) as base, ZipFile(bundles["joint"]) as trial:
        assert set(trial.namelist()) == set(base.namelist()) | {"mentor/preview_joint.py"}
        assert [k for k in base.namelist() if base.read(k) != trial.read(k)] == ["mentor/preview_levels.py"]
        assert trial.read("mentor/preview_joint.py").decode() == (
            ROOT / "src/ldm/mentor/preview_joint.py"
        ).read_text(encoding="utf8")


@pytest.fixture
def worker(bundles, monkeypatch):
    # Load the built archive's own top-level package without leaking imports to another test.
    original = {k: v for k, v in sys.modules.items() if k == "mentor" or k.startswith("mentor.")}
    for name in original:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(bundles["joint"]))
    try:
        endpoint = importlib.import_module("mentor.office_preview")
        assert str(bundles["joint"]) in endpoint.__file__
        yield endpoint
    finally:
        for name in tuple(sys.modules):
            if name == "mentor" or name.startswith("mentor."):
                del sys.modules[name]


def run(
    worker,
    monkeypatch,
    *,
    changed=None,
    purpose="operate",
    goal="保持",
    companion="preserve",
    wrong=False,
    inventory=("灯带2", "筒灯"),
    kind="保持",
    veto=None,
):
    calls = []
    named = {"筒灯": "设亮度", "灯带2": goal, "其余要求": "无"}

    def score(kind, context, text):
        assert text == TEXT
        calls.append(kind)
        result = dict(model="home-decision-9b", mode="advice", inference_ms=3, executed=False)
        if kind == "scene.catalog":
            return dict(result, action="delegate")
        assert kind == "request.purpose" and context == {}
        return dict(result, purpose=purpose)

    def roles(payload):
        calls.append("alias")
        assert payload["local_review"] is True
        assert "35" not in payload["instruction"] and "灯带2" not in payload["instruction"]
        a, b = payload["targets"]
        steps = [dict(target=a, action="bright", value="35" if wrong else payload["values"][0])]
        if companion != "preserve":
            steps.append(dict(target=b, action=companion, value=None))
        return json.dumps(
            dict(
                request_id=payload["request_id"], steps=steps, preserve=[b] if companion == "preserve" else []
            )
        )

    def complete(system, source, schema, limit):
        data = json.loads(source)
        assert data["原话"] == TEXT
        key = schema["required"][0]
        if key == "设备":
            calls.append("inventory")
            assert set(data) == {"原话"}
            assert "灯带2" not in system and "筒灯" not in system
            return json.dumps({key: inventory})
        if key == "筒灯":
            calls.append("named")
            assert data["本轮灯名"] == ["筒灯", "灯带2"]
            assert schema["required"] == list(named)
            assert schema["additionalProperties"] is False
            if changed == "duplicate":
                return json.dumps(named)[:-1] + ',"筒灯":"设亮度"}'
            if changed == "missing":
                return json.dumps({"筒灯": "设亮度", "灯带2": goal})
            return json.dumps(named | (changed or {}))
        default = {"地点": "默认", "时序判断": "没有时序词"}
        allowed = schema["properties"][key]["enum"]
        if "保持" in allowed:
            assert system.endswith("现在只问「灯带2」。")
            return json.dumps({key: kind})
        if veto in allowed:
            return json.dumps({key: veto})
        return json.dumps({key: default.get(key, allowed[0])})

    monkeypatch.setattr(worker.nine_wire, "_score", score)
    monkeypatch.setattr(worker.local_teacher, "_complete", complete)
    monkeypatch.setattr(worker.local_teacher, "suggest", roles)
    request = dict(schema=worker.native_power.SCHEMA, request_id="a" * 32, text=TEXT, synthetic_preview=True)
    reply = worker.synthetic_response(request)
    assert reply["binding"] == worker.native_power._binding(request)
    assert reply["synthetic_preview"] is True
    assert reply["cloud"] is reply["executed"] is reply["scheduled"] is False
    assert calls[:2] == ["scene.catalog", "request.purpose"]
    if purpose == "operate":
        assert sorted(calls[2:]) == ["alias", "inventory", "named"]
    else:
        assert len(calls) == 2
    return reply["message"].split("\n\n")[1]


def test_bound_alias_and_named_roles_agree(worker, monkeypatch):
    assert run(worker, monkeypatch) == "把筒灯亮度调到 35%，灯带2保持不变。"


def test_final_state_cannot_be_replaced_by_keep(worker, monkeypatch):
    assert "还是要它最后" in run(worker, monkeypatch, kind="另有要求")


def test_unlisted_object_vetoes_even_if_both_views_agree(worker, monkeypatch):
    assert "漏掉其他要求" in run(worker, monkeypatch, inventory=["灯带2", "音响", "筒灯"])


@pytest.mark.parametrize(
    "options",
    [dict(changed={"其余要求": tag}) for tag in ["其他设备", "位置", "时序", "其他效果", "非操作", "未知"]]
    + [
        dict(changed={"射灯": "关闭"}),
        dict(changed="missing"),
        dict(changed="duplicate"),
        dict(changed={"筒灯": "不明"}),
        dict(purpose="read"),
        dict(purpose="rule"),
        dict(wrong=True),
        dict(inventory=["灯带2", "灯带2"]),
        dict(inventory=["灯带2", None]),
        dict(inventory=["射灯", "灯带2"]),
        dict(inventory="灯带2"),
        dict(kind="不明"),
        dict(veto="待核实"),
        dict(veto="特殊效果"),
        dict(veto="讨论"),
        dict(veto="有要求"),
        dict(veto="明确时序词"),
        dict(goal="打开"),
        dict(companion="off"),
    ],
)
def test_one_disagreement_blocks_the_whole_preview(worker, monkeypatch, options):
    answer = run(worker, monkeypatch, **options)
    assert "35%" not in answer
    assert "保持不变" not in answer


@pytest.mark.parametrize(
    "actions",
    [
        [("筒灯", "bright"), ("灯带2", "bright")],
        [("筒灯", "bright"), ("筒灯", "off")],
        [("筒灯", "bright"), ("射灯", "on")],
        [("筒灯", "on"), ("灯带2", "off")],
        [("筒灯", "bright"), ("灯带2", "read")],
    ],
)
def test_conflicting_scope_or_effect_is_rejected(actions):
    plan = {"步骤": [{"设备": n, "动作": a} for n, a in actions], "保持原状": []}
    labels = {"bright": "设亮度", "read": "读取", "on": "打开", "off": "关闭"}
    raw = {n: labels[a] for n, a in actions} | {"其余要求": "无"}
    with pytest.raises(Rejected):
        joint._agree(TEXT, raw, plan)
