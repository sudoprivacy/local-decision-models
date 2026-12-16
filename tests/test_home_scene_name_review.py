import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp

SCENE = {"id": "scene-local", "name": "茶室待客", "description": "调暗茶室的灯"}
OTHER = {"id": "scene-two", "name": "收拾茶室", "description": "打开茶室的灯"}
CATALOG = {"revision": "a" * 64, "scenes": [SCENE, OTHER]}


def parse(text=SCENE["name"], *, scene_id=SCENE["id"], catalog=CATALOG, **extra):
    payload = {"catalog": catalog, "scene_id": scene_id, **extra}
    return hp.read_observation([
        {"role": "system", "content": hp.SCENE_NAME_REVIEW_PREFIX + json.dumps(payload)},
        {"role": "user", "content": text},
    ])["scene_name_review"]


@pytest.mark.parametrize("text", ["茶室待客。", " 茶室待客", "收拾茶室", "茶室待客先别执行", "怎么运行茶室待客？",
                                  "明早茶室待客", "取消茶室待客", "把茶室待客改个名", "茶室待客，然后开灯", None])
def test_raw_turn_has_to_match_selected_catalog_name(text):
    with pytest.raises(ValueError):
        parse(text)


@pytest.mark.parametrize("extra", [{"scene_id": "unregistered"}, {"scene_id": []}, {"approval": True},
                                    {"catalog": {**CATALOG, "revision": "bad"}},
                                    {"catalog": {**CATALOG, "scenes": [SCENE, SCENE]}},
                                    {"catalog": {**CATALOG, "scenes": [SCENE, {**OTHER, "name": SCENE["name"]}]}}])
def test_stale_ambiguous_or_overbroad_frames_are_invalid(extra):
    with pytest.raises(ValueError):
        parse(**extra)


@pytest.mark.parametrize("answers, expected", [
    (["operate", "operate"], "operate"), (["operate"], "unresolved"),
    (["operate", "passive"], "unresolved"), (["hold", "operate"], "unresolved"),
    (["help", "operate"], "unresolved"), (["rule", "operate"], "unresolved"),
    (["operate", "operate", "operate"], "unresolved"), (None, "unresolved"),
])
def test_two_model_choices_return_interpretation_only(answers, expected):
    frame = parse()
    assert frame == {"scene": SCENE, "revision": CATALOG["revision"]}
    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(purpose_adapter="trained")
    calls = []

    def vote(specs, role):
        assert role == "purpose"
        assert len(specs) == 2
        for state, _, _ in specs:
            assert state["员工原话"] == state["已登记场景"] == SCENE["name"]
            assert "场景使用约定" in state
        calls.append(specs)

        def choices():
            if answers is None:
                raise hp.TiedDecision(0)
            yield from answers
        return choices(), 206

    scorer.option_votes = vote
    assert scorer.review_scene_name(SCENE["name"], frame) == {
        "mode": "advice", "model": hp.MODEL, "revision": CATALOG["revision"], "scene_id": SCENE["id"],
        "purpose": expected, "inference_ms": 206, "executed": False}
    assert len(calls) == 1


def test_does_not_use_generic_adapter_or_plain_purpose_contract():
    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(purpose_adapter=None)
    with pytest.raises(ValueError):
        scorer.review_scene_name(SCENE["name"], parse())
    with pytest.raises(ValueError):
        hp.read_observation([
            {"role": "system", "content": hp.REQUEST_PURPOSE_PREFIX + json.dumps(CATALOG)},
            {"role": "user", "content": SCENE["name"]}])
