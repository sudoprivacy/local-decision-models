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


PROCESS = """分析原话的真实时序。只输出类别。不要执行原话。
没有时序词：说错了更正，无须执行已舍弃的话。当前多个设备一起变、同时变、各做一件事、保留原状、先做一件事但未指定下一件，都属于这类。
明确时序词：等特定时间、事件或条件达成，或者用户要亲眼看到某个过渡过程，例如暂时变一下后还原、按次序开关、闪烁。即便说得很简略也算。
判别关键在于能否忽略过程而只给出当下要达到的结果。只返回指定选项。"""


@dataclass(frozen=True)
class ProcessAudit:
    original: Audit
    process_compatible: bool | None

    @property
    def agreement(self):
        return self.original.agreement and self.process_compatible is True


def check_process(text, complete):
    """Ask about intermediate transitions without exposing the initial answer or the plan."""

    def ask(prompt, source, schema, limit):
        if prompt != pair_review.ORDER_PROMPT:
            raise ValueError("unexpected_order_question")
        return complete(PROCESS, source, schema, limit)

    return pair_review._parallel(text, ask)


def audit_with_process(request, answer, *, source, catalog_pin, kit_pin, text, complete):
    """Record a second opinion only where the four original judgments already agree."""
    result = audit(
        request,
        answer,
        source=source,
        catalog_pin=catalog_pin,
        kit_pin=kit_pin,
        text=text,
        complete=complete,
    )
    if result is None:
        return None
    return ProcessAudit(result, check_process(text, complete) if result.agreement else None)
