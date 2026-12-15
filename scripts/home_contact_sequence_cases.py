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


def additional_cases(label, channel):
    """Separate paraphrases for checking task coverage after the original comparison."""
    name = f"{label}第{channel}路触点"
    yield "alias", False, True, f"请把{label}的第{channel}路闭合"
    yield "keep-other", True, True, f"只断开{name}，别动其它设备"
    yield "different-lamp", False, False, f"接通{name}，把灯带1也关了"
    yield "other-light-first", True, False, f"开一下筒灯，另外请断开{name}"
    yield "other-curtain", False, False, f"闭合{name}并拉开窗帘"
    yield "other-read", True, False, f"查一下室内照度，再断开{name}"
    yield "brief", False, False, f"先接通{name}再切回去"
    yield "swap", True, False, f"把{name}先断开随后再接通"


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
