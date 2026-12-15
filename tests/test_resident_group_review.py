"""Check the employee wire format, raw user input, ordered decisions, and abstention."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp
from home_resident_group_review import SCHEMA, validate_inventory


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


def test_provider_requires_the_trained_role_and_preserves_the_original_turn(monkeypatch):
    import home_resident_group_review as review

    raw = "  窗前的两盏亮起来。  "
    frame = observation()
    system = {"role": "system", "content": SCHEMA + "\n" + json.dumps(frame)}
    user = {"role": "user", "content": raw}
    assert hp.read_observation([system, user]) == {"group_power_review": frame}
    with pytest.raises(ValueError):
        hp.read_observation([user, system])
    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace()
    with pytest.raises(ValueError, match="not configured"):
        scorer.score_group_power_review(raw, frame)
    calls = []
    def unavailable(path, text, observation):
        calls.append((path, text, observation))
        raise OSError("Trained role unavailable")
    monkeypatch.setattr(review, "trained_group_review", unavailable)
    scorer.args.trained_group_review_socket = Path("review.sock")
    with pytest.raises(OSError, match="Trained role unavailable"):
        scorer.score_group_power_review(raw, frame)
    assert calls == [(scorer.args.trained_group_review_socket, raw, frame)]


def test_review_rejects_repeated_identities():
    for key in ("label", "name"):
        frame = observation()
        frame["lamps"][1][key] = frame["lamps"][0][key]
        with pytest.raises(ValueError, match="Ambiguous"):
            validate_inventory(frame)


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
