import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "preview", Path(__file__).resolve().parents[1] / "scripts/home_decision_provider.py"
)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


@pytest.mark.parametrize("enabled,multiple,text,expected", [
    (True, False, "收工", True),
    (False, False, "收工", False),
    (True, True, "收工", False),
    (True, False, "请问收工是指什么", False),
    (True, False, "等下收工", False),
    (True, False, "收工 ", False),
])
def test_title_reuse_only_schedules_exact_single_catalog(monkeypatch, enabled, multiple, text, expected):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(scene_intent_adapter="fixture", reuse_scene_titles=enabled)
    entry = {"id": "e1", "name": "收工", "description": "关灯"}
    other = {"id": "e2", "name": "到达", "description": "开灯"}
    catalog = {"revision": "b" * 64, "scenes": [entry, other] if multiple else [entry]}
    calls = []

    def vote(specs, role, **opts):
        (state, _, options), = specs
        assert state["用户原话"] == text
        calls.append((role, opts))
        chosen = True if role == "scene_intent" else "e1"
        assert chosen in options
        return iter([chosen]), 7

    scorer.option_votes = vote
    result = scorer.registered_scene(text, catalog)
    assert result["action"] == "run_scene" and result["inference_ms"] == 14 and result["executed"] is False
    opt = {"scene_title": True} if expected else {}
    assert calls == [("scene_intent", opt), ("default", opt)]


@pytest.mark.parametrize("second", ["operate", "passive"])
def test_name_review_still_requires_both_votes_on_repeat(monkeypatch, second):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(purpose_adapter="fixture", reuse_scene_titles=True)
    frame = {"scene": {"id": "e1", "name": "收工", "description": "关灯"}, "revision": "b" * 64}
    calls = []

    def vote(specs, role, **opts):
        assert len(specs) == 2 and role == "purpose" and opts == {"scene_title": True}
        assert all(state["员工原话"] == "收工" for state, _, _ in specs)
        calls.append(role)
        return iter(("operate", second)), 9

    scorer.option_votes = vote
    for _ in range(2):
        result = scorer.review_scene_name("收工", frame)
        assert result["purpose"] == ("operate" if second == "operate" else "unresolved")
        assert result["executed"] is False
    with pytest.raises(ValueError):
        scorer.review_scene_name("不要收工", frame)
    assert len(calls) == 2
