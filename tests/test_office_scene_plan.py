import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"))
from office_scene_plan import prepare


@pytest.fixture
def site():
    steps = [{"targets": family, "goal": goal} for family, goal in (
        ("room_lamps", False), ("room_curtains", 50), ("room_contacts", False))]
    recipe = {"id": "s1", "name": "Fixture scene", "steps": steps}
    status = {"room_id": 2, "node_id": 1, "gateway_identity": "fixture", "read_nodes": []}
    employee = dict(room_lamp_control=True, room_named_lamp_control=True, room_batch_control=True,
                    channel_control=True, curtain_control=True, room_batch_contacts=[], curtain_positions=[50])
    snapshot = {"devices": [], "absolute_lamp_power": True, "lamp_bindings": {}}
    kinds = [3, 3, 3, 3, 6, 13, 13, 13, 13, 7, 7, 129, 129]
    for number, kind in enumerate(kinds, start=1):
        label = f"device-{number}"
        status["read_nodes"].append(dict(label=label, room_id=2, node_id=number, product_type=kind))
        state = {}
        row = dict(label=label, online=True, state=state, product_type=kind)
        if kind == 3:
            row.update(display_name=label, demo_lamp=number == 1)
            state["power"] = number == 1
            grant = {} if number == 1 else {"target_handle": f"{number:064x}"}
            snapshot["lamp_bindings"][label] = {**grant, "bound": True}
        elif kind == 6:
            state.update(position_percent=75, target_position_percent=75, travel_calibrated=True)
        elif kind in (7, 13):
            channels = (1,) if number in (6, 7) else (1, 2)
            state["channel_power"] = {str(ch): True for ch in channels}
            employee["room_batch_contacts"].extend([label, ch] for ch in channels)
        snapshot["devices"].append(row)
    return recipe, status, employee, snapshot


def test_whole_scene_is_versioned_independently_of_live_state_and_row_order(site):
    recipe, status, employee, snapshot = site
    first = prepare(*site)
    assert len(first["members"]) == 15
    assert [m["property"] for m in first["members"]] == ["power"] * 4 + ["position_percent"] + ["channel_power"] * 10
    assert sum(before != m["goal"] for m, before in zip(first["members"], first["observations"])) == 12
    snapshot["devices"][0]["state"]["power"] = False
    snapshot["devices"].reverse()
    status["read_nodes"].reverse()
    second = prepare(*site)
    assert second["revision"] == first["revision"] and second["observations"] != first["observations"]
    recipe["steps"][1]["goal"] = 25
    employee["curtain_positions"].append(25)
    assert prepare(*site)["revision"] != first["revision"]


def test_wave_size_is_bound_to_the_registered_revision(site):
    recipe, _, _, _ = site
    assert prepare(*site)["max_parallel_nodes"] == 1
    step = recipe["steps"][-1]
    step["max_parallel_nodes"] = 5
    with pytest.raises(ValueError):
        prepare(*site)
    step["execution"] = "independent_nodes"
    for capability in (None, False, 1, "true"):
        site[3]["bounded_contact_io"] = capability
        with pytest.raises(ValueError):
            prepare(*site)
    site[3]["bounded_contact_io"] = True
    wide = prepare(*site)
    assert wide["max_parallel_nodes"] == 5
    del step["max_parallel_nodes"]
    original = prepare(*site)
    assert original["max_parallel_nodes"] == 3
    assert original["revision"] != wide["revision"]
    assert original["members"] == wide["members"]
    recipe["steps"][1]["max_parallel_nodes"] = 2
    with pytest.raises(ValueError):
        prepare(*site)


@pytest.mark.parametrize("limit", [None, False, True, 0, -1, 6, 5.0, "5"])
def test_invalid_wave_size_fails_before_dispatch(site, limit):
    site[3]["bounded_contact_io"] = True
    site[0]["steps"][-1].update(execution="independent_nodes", max_parallel_nodes=limit)
    with pytest.raises(ValueError):
        prepare(*site)


@pytest.mark.parametrize("variation", [
    "no_group", "unbound_lamp", "incomplete_room", "unregistered_contact", "duplicate_step",
    "moving_curtain", "unregistered_position", "boolean_position", "offline", "duplicate_address",
])
def test_unresolved_member_fails_whole_plan(site, variation):
    recipe, status, employee, snapshot = site
    rows = snapshot["devices"]
    if variation == "no_group":
        employee["room_batch_control"] = False
    elif variation == "unbound_lamp":
        snapshot["lamp_bindings"]["device-2"]["bound"] = False
    elif variation == "incomplete_room":
        rows.pop()
    elif variation == "unregistered_contact":
        employee["room_batch_contacts"].pop()
    elif variation == "duplicate_step":
        recipe["steps"].append(recipe["steps"][0].copy())
    elif variation == "moving_curtain":
        rows[4]["state"]["target_position_percent"] = 0
    elif variation == "unregistered_position":
        employee["curtain_positions"] = [75]
    elif variation == "boolean_position":
        recipe["steps"][1]["goal"] = True
    elif variation == "offline":
        rows[5]["online"] = False
    elif variation == "duplicate_address":
        status["read_nodes"][2]["node_id"] = status["read_nodes"][3]["node_id"]
    with pytest.raises(ValueError):
        prepare(*site)
