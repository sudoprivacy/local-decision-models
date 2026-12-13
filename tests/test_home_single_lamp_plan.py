from pathlib import Path
import json
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_single_lamp_plan import ABSTAIN, plan_options, review
from home_single_lamp_plan_training import generate


def read_fixture(raw, votes, *, target_power=False, action="clarify", seen="same", duplicate=False):
    data = {"observed_at": "same", "lamp_kelvin_choices": {"x": [4000]}, "devices": [
        {"label": "x", "display_name": "甲灯", "online": True, "product_type": 3, "state": {"power": target_power}},
        {"label": "y", "display_name": "甲灯" if duplicate else "乙灯", "online": True, "product_type": 3,
         "state": {"power": True}},
        {"label": "z", "display_name": "帘", "online": True, "product_type": 4, "state": {"position_percent": 20}},
    ]}
    advice = dict(mode="advice", model="home-decision-9b", executed=False, observed_at=seen,
                  action=action, inference_ms=300, target="clarify")
    def score(questions, adapter):
        assert adapter == "power_plan"
        a, b = questions
        assert a[0]["员工原话"] == raw and a[:2] == b[:2]
        assert list(a[2]) == list(reversed(b[2]))
        assert a[2][None] == ABSTAIN and all(vote in a[2] for vote in votes)
        return iter(votes), 50
    return review(SimpleNamespace(option_votes=score), raw, data, advice)


def test_power_proof_uses_selected_identity_and_original_reading():
    ans, ms = read_fixture("给甲灯通电，不改其他参数。", [("甲灯", True)] * 2)
    assert ms == 50 and ans["executed"] is False and ans["action"] == "turn_on"
    assert ans["room_power_confirmation"] == {"target":"x", "before":False, "action":"turn_on"}
    assert not {"room_kelvin", "room_brightness", "same_lamp_open"}.intersection(ans)
    kept, _ = read_fixture("给甲灯通电，不改其他参数。", [("甲灯", True)] * 2, target_power=True)
    assert kept["action"] == "keep" and "room_power_confirmation" not in kept


@pytest.mark.parametrize("votes", [
    [None, None], [("甲灯", True), ("乙灯", True)], [("甲灯", True), ("甲灯", False)], [None, ("甲灯", True)]
])
def test_disagreement_or_abstention_keeps_the_original_answer(votes):
    assert read_fixture("请打开甲灯和乙灯。", votes) == (None, 50)


@pytest.mark.parametrize("kw", [{"seen":"other"}, {"action":"future_rule"}, {"duplicate":True}])
def test_ineligible_context_skips_inference(kw):
    assert read_fixture("请开甲灯", [], **kw) == (None, 0)


def test_training_is_reproducible_disjoint_and_balanced():
    hold = {"点亮玄关灯。"}
    rows = generate(hold)
    assert rows == generate(hold) and len(rows) == 320
    texts = {json.loads(r["state"])["员工原话"] for r in rows}
    assert len(texts) == 320 and not texts.intersection(hold)
    targets = [q["options"][q["gold"]] for r in rows for q in r["questions"]]
    assert targets.count(ABSTAIN) == 160
    assert sum("的电源打开" in t for t in targets) == 80
    assert sum("的电源关闭" in t for t in targets) == 80


def test_complete_plans_cover_each_target_direction_once():
    _, _, options = plan_options("甲灯就开一下", ["甲灯", "乙灯"], ["甲灯", "乙灯", "帘"])
    assert set(options) == {("甲灯", True), ("甲灯", False), ("乙灯", True), ("乙灯", False), None}
