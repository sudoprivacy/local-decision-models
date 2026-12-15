"""The shared base is serial. The readout, input template and LoRA remain role-specific."""
from types import SimpleNamespace

import pytest

from home_shared_group_review import ROLE, reviewing


class Roles:
    def __init__(self):
        self.model = SimpleNamespace(active_adapters=["purpose"], set_adapter=self.switch)
        self.active = "purpose"
        self.log = []

    def switch(self, name):
        self.model.active_adapters = [name]
        self.log.append(name)

    def select(self, name):
        if self.active != name:
            self.switch(name)
            self.active = name


def test_selects_only_review_adapter_then_restores_original_on_failure():
    slots = Roles()
    with pytest.raises(RuntimeError, match="score"):
        with reviewing(slots):
            assert slots.model.active_adapters == [ROLE] and slots.active is None
            with pytest.raises(ValueError, match="active"):
                with reviewing(slots):
                    pytest.fail("recursive switch")
            raise RuntimeError("score")
    assert slots.active == "purpose" and slots.model.active_adapters == ["purpose"]
    with reviewing(slots):
        assert slots.model.active_adapters == [ROLE]
    assert slots.log == [ROLE, "purpose", ROLE, "purpose"]


def test_refuses_changed_role_before_and_after_review():
    slots = Roles()
    slots.model.active_adapters = ["other"]
    with pytest.raises(ValueError, match="active"):
        with reviewing(slots):
            pytest.fail("mismatch")
    assert slots.log == []
    slots.model.active_adapters = ["purpose"]
    slots.select = lambda name: None
    with pytest.raises(ValueError, match="restore"):
        with reviewing(slots):
            pass
    assert slots.active is None


def test_failed_review_activation_restores_previous_adapter():
    slots = Roles()
    slots.model.set_adapter = lambda name: None
    with pytest.raises(ValueError, match="select"):
        with reviewing(slots):
            pytest.fail("no independent role")
    assert slots.active == "purpose" and slots.model.active_adapters == ["purpose"]


def test_response_cannot_claim_a_write_or_borrow_a_sample():
    from home_resident_group_review import SCHEMA, validate_result

    snapshot = {"observed_at": "2026-01-01T01:00:00+00:00",
                "lamps": [{"label": k, "name": k} for k in ("a", "b")]}
    advice = dict(mode="advice", executed=False, model="home-decision-9b", schema=SCHEMA, scope="immediate",
                  goals={"a": "off", "b": "on"}, inference_ms=31, observed_at=snapshot["observed_at"])
    assert validate_result(advice, snapshot) is advice
    for delta in ({"executed": True}, {"observed_at": "earlier"}, {"goals": {"a": "off"}},
                  {"goals": {"a": "off", "b": "on", "c": "keep"}}, {"scope": "unverified"}):
        with pytest.raises(ValueError):
            validate_result({**advice, **delta}, snapshot)
