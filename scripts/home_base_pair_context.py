"""Paired, offline inputs for testing two unambiguous registered lamp names.

Use the same exact room, spelling view, option order and questions as the
existing pair scorer. Do not supply the desired result or any execution data.
"""

from copy import deepcopy

import home_base_goal_replay as replay
import home_base_lamp_sets as sets
import home_base_quantity_preview as amounts
import home_base_room_service as service
import home_base_set_session as groups

from ldm import home_base as home


def questions(catalog, text, *, context):
    """Build the primary scoring batch only. Never select or apply a plan."""
    if type(context) is not bool:
        raise ValueError("invalid_pair_experiment")
    record, _ = service._view(catalog, text, service._registered_names(catalog))
    room = amounts._input(record)
    refs = home._reference_spans(room.devices, text)
    if (
        len(refs) != 2
        or refs[0][2] == refs[1][2]
        or any(obj.kind != "lamp" for _, _, obj in refs)
        or amounts.amounts(room, text)
        or groups._mixed_alias(catalog, record, shared_endings=True)
        or sets.project(record, shared_endings=True) is not None
    ):
        raise ValueError("two_individual_lamps_required")
    lamps = {obj.name: home.KINDS["lamp"] for _, _, obj in refs}
    parts = replay.questions(record, final_state=True)
    rows = deepcopy([(item["state"], item["question"]) for item in parts])
    if len(rows) != 4:
        raise ValueError("unexpected_pair_layout")
    for state, _ in rows:
        if state["房间"] != room.name or state["用户原话"] != text or state["点名对象"] != lamps:
            raise ValueError("different_registered_pair")
        if context:
            state["本房间已登记的完整设备名"] = list(state["点名对象"])
            state["地点核对"] = "登记名称内部的字属于名字。若用户另外指定了别的地点，不操作本房间。"
    return rows
