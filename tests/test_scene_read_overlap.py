import importlib.util
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

source = Path(__file__).resolve().parents[1] / "scripts/diagnose_scene_read_overlap.py"
spec = importlib.util.spec_from_file_location("scene_read_overlap", source)
overlap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlap)


def test_read_can_run_during_scene_selection():
    reading, selected = Event(), Event()
    def read():
        reading.set()
        assert selected.wait(2)
        return "snapshot"
    def select():
        assert reading.wait(2)
        selected.set()
        return "vote"
    assert overlap.read_with_vote(read, select) == ("snapshot", "vote")


@pytest.mark.parametrize("action,scene,good", [
    ("delegate", None, True), ("clarify_scene", None, True), ("run_scene", "s1", True),
    ("run_scene", "other", False), ("delegate", "s1", False), ("turn_on", None, False)])
def test_only_registered_decisions_are_reusable(action, scene, good):
    catalog = {"revision": "sample", "scenes": [{"id": "s1"}]}
    raw = "原始请求不作改写"
    def score(request, frame, text):
        prefix, value = frame.split("\n", 1)
        assert prefix == "residential.scene.catalog.v1" and json.loads(value) == catalog and text == raw
        return SimpleNamespace(text=json.dumps(dict(mode="advice", executed=False, model="home-decision-9b",
                 inference_ms=2, revision="sample", action=action, scene_id=scene)))
    if good:
        assert overlap.catalog_decision(score, None, raw, catalog)["action"] == action
    else:
        with pytest.raises(ValueError):
            overlap.catalog_decision(score, None, raw, catalog)
