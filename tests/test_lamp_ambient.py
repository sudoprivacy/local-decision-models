from collections import Counter
from copy import deepcopy

import pytest
from home_lamp_ambient_cases import LIGHT_LEVELS, condition, trials


def fixture():
    return {"devices": [
        *[dict(label=str(i), display_name=f"小灯{i}", product_type=3, online=True, state={"power": False})
          for i in range(4)],
        *[dict(label=str(i), product_type=138, online=True,
               state={"illuminance_lux": 72, "motion_detected": True}) for i in (5, 6)],
    ], "observed_at": "fixture"}


def test_conditions_preserve_original_and_only_change_requested_fields():
    room = fixture()
    initial = deepcopy(room)
    for levels in LIGHT_LEVELS:
        sample = condition(room, levels, True)
        devices = sample["devices"]
        assert [d["state"]["illuminance_lux"] for d in devices[-2:]] == list(levels)
        for d in devices[-2:]:
            d["state"]["illuminance_lux"] = 72
        for d in devices[:4]:
            assert d["state"]["power"] is True
            d["state"]["power"] = False
        assert sample == room == initial


def test_power_advice_checks_entire_scope_and_direction():
    cases = list(trials(fixture()))
    assert len({q.text for q in cases}) == len(cases) == 34
    assert Counter(q.kind for q in cases) == dict(casual=8, direct=8, scoped=8, hold=8, all=2)
    base = dict(mode="advice", executed=False)
    for q in cases:
        response = dict(base, action=q.action or "hold", target=q.targets[0] if q.targets else None)
        if q.kind == "all":
            response.update(target="group", members=list(reversed(q.targets)))
            assert not q.matches({**response, "members": [*q.targets, q.targets[0]]})
            assert not q.matches({**response, "members": list(q.targets[1:])})
        elif q.targets:
            assert not q.matches({**response, "members": ["unexpected"]})
            assert not q.matches({**response, "target": "unknown"})
        assert q.matches(response)
        assert not q.matches({**response, "action": "turn_off" if q.action == "turn_on" else "turn_on"})
        assert not q.matches({**response, "executed": True})
        assert not q.matches({**response, "mode": "preview"})


def test_invalid_or_incomplete_fixture():
    room = fixture()
    for levels in ((1,), (True, 6), (1, -1), (1, 2, 3)):
        with pytest.raises(ValueError):
            condition(room, levels, False)
    room["devices"][0]["display_name"] = "小灯2"
    with pytest.raises(ValueError):
        list(trials(room))
    room["devices"][-1]["online"] = False
    with pytest.raises(ValueError):
        condition(room, (1, 2), False)
