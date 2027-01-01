"""Compare a pinned room proposal with independent local language judgments.

This is an offline audit. No signature, changed plan, device ID, or controller.
The reader of a verdict must not treat agreement as a grant of authority.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import home_base_lamp_session as lamps
import home_base_office_room as office
import home_base_room_service as service

from ldm.home_base_yeelight import from_snapshot
from ldm.mentor import pair_instruction, pair_review, power_review


@dataclass(frozen=True)
class Audit:
    same_goals: bool
    instruction: pair_instruction.Instruction
    parallel: bool
    place: bool

    @property
    def agreement(self):
        return self.same_goals and self.instruction.immediate and self.parallel and self.place


def audit(request, answer, *, source, catalog_pin, kit_pin, text, complete):
    """Review two explicitly named lamps in a verified room. Return None outside that scope."""
    doc, plan = office.session_advice(
        request, answer, text, source, catalog_pin, kit_pin, True, True, room_options=True
    )
    if (
        plan["route"] != "write"
        or answer["scope_batches"]
        or len(plan["steps"]) + len(plan["preserve"]) != 2
        or any(step["operation"] not in ("on", "off") for step in plan["steps"])
        or not lamps._grounded(doc, text, plan, True)
    ):
        return None
    view, reverse = service._view(doc, text, service._registered_names(doc))
    room = from_snapshot(
        doc["room"], view["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", []))
    )
    names = tuple(device.name for device in room.devices if device.kind == "lamp")
    if not 2 <= len(names) <= 8:
        return None

    # None of these calls receives the proposal, a previous answer or device state.
    with ThreadPoolExecutor(max_workers=3) as pool:
        purpose = pool.submit(pair_instruction.classify, text, complete)
        parallel = pool.submit(pair_review._parallel, text, complete)
        place = pool.submit(power_review.place_check, text, names, complete)
        roles = pair_instruction.read_roles(text, names, complete)
    literal = service._canonical(plan, {owner: alias for alias, owner in reverse.items()})
    expected = {step["device"]: step["operation"] for step in literal["steps"]}
    expected.update(dict.fromkeys(literal["preserve"], "preserve"))
    mentions = roles["涉及设备"]
    same = (
        len(mentions) == 2
        and set(mentions) == set(expected)
        and all(
            pair_review.ROLES.get(roles[name]) == expected[name]
            if name in expected
            else roles[name] == "未提及"
            for name in names
        )
    )
    return Audit(same, purpose.result(), parallel.result(), place.result())
