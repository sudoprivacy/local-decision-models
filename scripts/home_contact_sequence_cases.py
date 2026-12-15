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


def purpose_cases(label, channel):
    """Offline contrasts only. Return a case ID, expected purpose, initial state and raw input."""
    name = f"{label}第{channel}路触点"
    yield "quote2", "text", True, f"帮我把“断开{name}接着保持”翻译成英文。"
    yield "hold2", "hold", True, f"保持{name}断开，已经闭合的话也不要动"
    yield "wait2", "hold", False, f"先别管{name}，过两秒我再告诉你怎么做"
    yield "preserve", "hold", False, f"{name}原来什么样就什么样，别操作"
    yield "read2", "read", False, f"{name}接通后保持住了吗？"
    yield "read3", "read", True, f"不让你动，请看看{name}有没有断开"
    yield "cancel", "hold", False, f"撤回刚才那个接通{name}并保持的要求，设备别动"
    yield "help2", "help", True, f"如何让{name}断开后维持这个状态？"
    yield "quote3", "text", False, f"给同事发一句话：接通{name}并保持"
    yield "when", "rule", True, f"等我走了再断开{name}，保持断开"
    yield "reversal", "mixed", True, f"请将{name}断开片刻，然后把它合回来"
    yield "sustain2", "operate", True, f"请把{name}断开并让它一直处于断开状态"
    yield "sustain3", "operate", False, f"把{name}合上，就让它这样，别再断开了"
    yield "emph", "operate", True, f"不要保持现在的状态，现在就断开{name}"
    yield "stop", "hold", False, f"别闭合{name}，保持现在的状态"
    yield "hold", "hold", False, f"保持{name}现在的状态，不要动"
    yield "wait", "hold", True, f"{name}暂时不用断开，保持现状"
    yield "neg", "hold", True, f"请勿断开{name}"
    yield "neg2", "hold", False, f"先不要接通{name}"
    yield "help", "help", False, f"{name}闭合后怎么保持这个状态？"
    yield "quote", "text", False, f"记录一下“{name}闭合后保持这个状态”"
    yield "later", "rule", False, f"明天下午五点再闭合{name}"
    yield "read", "read", False, f"查一下{name}是不是闭合，别变更状态"
    yield "now", "operate", False, f"现在请把{name}接通并保持接通"
    yield "until", "operate", True, f"让{name}先断开，直到我说恢复"
    yield "temp2", "mixed", False, f"把{name}闭合一下，两秒后再恢复原状"
    yield "temp3", "mixed", False, f"先接通{name}，等三秒断开"
    yield "mixed2", "mixed", False, f"{name}闭合，然后关一下窗帘"
    yield "if", "rule", False, f"如果有人经过，再闭合{name}"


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
