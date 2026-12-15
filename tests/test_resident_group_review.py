"""Check the employee wire format, raw user input, ordered decisions, and abstention."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp
from home_resident_group_review import SCHEMA, agreed_goals, validate_inventory


def observation():
    return {"observed_at": "2026-12-15T13:00:00+00:00",
            "lamps": [{"label": label, "name": name}
                      for label, name in zip(("A", "B", "C"), ("窗前灯1", "吊灯", "窗前灯2"), strict=True)]}


def test_trained_role_can_validate_inventory_without_the_room_scorer(monkeypatch):
    import importlib.util

    monkeypatch.setitem(sys.modules, "home_room_selection", None)
    path = Path(__file__).resolve().parents[1] / "scripts" / "home_resident_group_review.py"
    spec = importlib.util.spec_from_file_location("standalone_group_review", path)
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    review.validate_inventory(observation())


def test_provider_review_preserves_raw_text_and_uses_one_resident_batch():
    raw = "窗前的两盏亮起来。"
    frame = observation()
    system = {"role": "system", "content": SCHEMA + "\n" + json.dumps(frame)}
    user = {"role": "user", "content": raw}
    assert hp.read_observation([system, user]) == {"group_power_review": frame}
    with pytest.raises(ValueError):
        hp.read_observation([user, system])
    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(resident_group_review=True)
    calls = []
    def score(specs, role):
        calls.append(role)
        assert len(specs) == 8
        assert all(state["员工原话"] == raw for state, _, _ in specs)
        assert specs[0][0]["本房间登记的所有灯"] == specs[4][0]["本房间登记的所有灯"][::-1]
        assert specs[0][0]["房间登记灯组"]["全部窗前灯"] == ["窗前灯1", "窗前灯2"]
        return iter(["on", "turn_on", "preserve", "turn_on"] * 2), 44
    scorer.option_votes = score
    result = scorer.score_group_power_review(raw, frame)
    assert result == {"schema": SCHEMA, "mode": "advice", "model": hp.MODEL, "executed": False,
                      "observed_at": frame["observed_at"], "inference_ms": 44, "scope": "immediate",
                      "goals": {"A": "on", "B": "keep", "C": "on"}}
    assert calls == ["default"]
    scorer.args.resident_group_review = False
    with pytest.raises(ValueError, match="not enabled"):
        scorer.score_group_power_review(raw, frame)
    assert calls == ["default"]


@pytest.mark.parametrize("reverse", [
    ["off", "turn_off", "preserve", "turn_off"],
    ["on", "turn_on", "turn_on", "preserve"],
    ["on", "turn_on", "unclear", "turn_on"],
    ["keep", "turn_on", "preserve", "turn_on"],
    ["other", "turn_on", "preserve", "turn_on"],
    ["on", "turn_on", "turn_off", "turn_on"],
    ["on", "preserve", "preserve", "turn_on"],
])
def test_no_group_advice_when_direction_members_scope_or_inventory_order_disagree(reverse):
    assert agreed_goals(observation()["lamps"], ["on", "turn_on", "preserve", "turn_on"], reverse) == {}


def test_no_claim_if_one_member_score_is_tied():
    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(resident_group_review=True)
    def tied():
        yield "off"
        raise hp.TiedDecision(0)
    scorer.option_votes = lambda *args: (tied(), 19)
    result = scorer.score_group_power_review("全部熄灭", observation())
    assert result["goals"] == {} and result["scope"] == "unverified" and result["inference_ms"] == 19


def test_reverse_inventory_uses_lamp_ids_and_rejects_incomplete_responses():
    lamps = observation()["lamps"]
    first = ["off", "turn_off", "turn_off", "preserve"]
    assert agreed_goals(lamps, first, ["off", "preserve", "turn_off", "turn_off"]) == {
        "A": "off", "B": "off", "C": "keep"}
    with pytest.raises(ValueError):
        agreed_goals(lamps, first, ["off", "preserve", "turn_off"])
    for field in ("name", "label"):
        bad = observation()
        bad["lamps"][1][field] = bad["lamps"][0][field]
        with pytest.raises(ValueError):
            validate_inventory(bad)


@pytest.mark.parametrize("change", [
    {"observed_at": "2026-12-15T13:00:00"}, {"lamps": []},
    {"lamps": [{"name": "灯1", "label": "灯1", "p": True}] * 2}, {"selected": ["A", "B"]},
])
def test_review_rejects_proposed_plan_and_ambiguous_observations(change):
    with pytest.raises(ValueError):
        validate_inventory({**observation(), **change})

@pytest.mark.parametrize("alter", [
    {"observed_at": "old"}, {"executed": True}, {"model": "other"}, {"goals": {"A": "on"}},
    {"inference_ms": False}, {"scope": "unverified", "goals": {"A": "off"}},
    {"goals": {"A": "off", "B": "off", "C": 1}},
])
def test_trained_result_cannot_cross_samples_or_invent_members(monkeypatch, alter):
    import io
    from unittest.mock import MagicMock
    import home_resident_group_review as review
    frame = observation()
    result = dict(schema=SCHEMA, model=hp.MODEL, mode="advice", executed=False, observed_at=frame["observed_at"],
                  inference_ms=5, scope="immediate", goals={"A": "on", "B": "keep", "C": "on"})
    client = MagicMock()
    client.__enter__.return_value = client
    monkeypatch.setattr(review, "socket", SimpleNamespace(AF_UNIX=1, SOCK_STREAM=1, socket=lambda *_: client))
    def receive(obj):
        client.makefile.return_value = io.BytesIO(json.dumps(obj).encode() + b"\n")
        return review.trained_group_review("test.sock", "  开两盏灯  ", frame)
    assert receive(result) == result
    assert json.loads(client.sendall.call_args.args[0]) == {"text": "  开两盏灯  ", "observation": frame}
    with pytest.raises(ValueError):
        receive({**result, **alter})
