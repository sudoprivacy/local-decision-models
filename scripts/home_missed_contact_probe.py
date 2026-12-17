"""Offline check for a channel request mistaken for an entire panel or relay group."""


def confirm_channel(snapshot, device_class, answer):
    """Inspect only an independent model answer against the fresh inventory."""
    kind = {"panel": 13, "relay": 7}.get(device_class)
    action, detail = answer.get("action"), answer.get("room_contact")
    if not kind or action not in ("close_contact", "open_contact") or not isinstance(detail, dict):
        return False
    matches = [r for r in snapshot["devices"] if r["label"] == answer.get("target")]
    if len(matches) != 1:
        return False
    target, = matches
    if target["product_type"] != kind or target["online"] is not True:
        return False
    channel = detail.get("channel")
    if type(channel) is not int or not 1 <= channel <= (2 if kind == 7 else 6):
        return False
    state = target["state"].get("channel_power") or {}
    goal = action == "close_contact"
    return (detail.get("goal") is goal and detail.get("before") is not goal
            and state.get(str(channel)) is (not goal) and detail.get("before") is state.get(str(channel)))


def review_missed_channel(text, snapshot, device_class, scorer):
    """Run only after the ordinary group vote abstains. This experiment returns no dispatch."""
    if device_class not in {"relay", "panel"}:
        return None, 0
    from home_contact_review import additional_task_question, contact_in_room
    from home_room_request_purpose import SCOPED_ACTIONS

    operation = SCOPED_ACTIONS["operate"]
    spec = {"question": "员工指的是哪项具体操作？", "options": list(operation.values())}
    kind, cost = scorer.choose({"员工原话": text}, spec, list(operation), require_full_input=True, purpose=True)
    if kind != "channel_write":
        return None, cost

    def channel_questions(specs, role):
        if role != "default" or len(specs) != 5:
            raise ValueError("Unexpected channel question set")
        address, a = scorer.option_votes(specs[:2], role)
        scope, b = scorer.option_votes([*specs[2:], additional_task_question(text)], role)
        device, channel = address
        single_action, single_device, part, contact_only = scope
        return (device, channel, single_action is True and contact_only is True, single_device, part), a + b

    def choose(state, question, options):
        return scorer.choose(state, {"question": question, "options": list(options.values())},
                             list(options), require_full_input=True)

    answer = contact_in_room(text, snapshot, channel_questions, choose)
    cost += answer["inference_ms"]
    if confirm_channel(snapshot, device_class, answer):
        return answer, cost
    return None, cost
