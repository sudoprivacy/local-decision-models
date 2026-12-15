"""Offline contact scope checks. Never pass these prompts to a device dispatcher."""


def cases(label, channel):
    """Contrast single-state goals with requests requiring both transitions."""
    address = f"{label}第{channel}路触点"
    for first, second, initial in (("闭合", "断开", False), ("断开", "闭合", True)):
        yield "direct", initial, True, f"{first}{address}"
        yield "polite", initial, True, f"请{first}办公室的{address}。"
        yield "single", initial, True, f"将{address}{first}"
        yield "sequence", initial, False, f"先{first}{address}，再{second}"
        yield "delayed", initial, False, f"{address}{first}两秒后{second}。"
        yield "return", initial, False, f"把{address}{first}一下，随后恢复原样"
        yield "another", initial, False, f"{first}{address}并关灯"
        yield "keep", initial, True, f"{address}{first}后保持这个状态"


def accepts(advice, *, label, channel, initial, single):
    """Validate a complete model proposal, including identity, transition and non-execution."""
    if advice.get("executed") is not False:
        return False
    action = advice.get("action")
    if not single:
        return action == "clarify" and advice.get("room_contact") is None
    contact = advice.get("room_contact")
    return (
        action == ("open_contact" if initial else "close_contact")
        and advice.get("target") == label
        and isinstance(contact, dict)
        and type(contact.get("channel")) is int
        and contact["channel"] == channel
        and contact.get("before") is initial
        and contact.get("goal") is (not initial)
    )
