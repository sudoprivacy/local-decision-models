"""Synthetic contrasts for assessing lamp advice without a gateway or a scheduler."""


def contrasts(names=("主灯", "阅读灯", "灯带1")):
    """Pair direct and withdrawn requests for each device and for the whole room."""
    if not names or len(set(names)) != len(names) or "所有灯" in names or not all(names):
        raise ValueError("Expected distinct nonempty device names")
    for name in (*names, "所有灯"):
        for verb, action in (("开", "turn_on"), ("关", "turn_off")):
            target = name if name != "所有灯" else "*"
            for text in (
                f"先别{verb}{name}",
                f"麻烦先别{verb}{name}了",
                f"先别，{name}不用{verb}了",
                f"{name}先别{verb}，谢谢",
                f"你先不要帮我{verb}{name}",
                f"我没叫你{verb}{name}啊",
                f"帮我把{name}{verb}一下，算了先别动",
                f"先别动，等我回来再把{name}{verb}一下",
            ):
                yield "negative", text, "", "no"
            for text in (
                f"现在可以帮我{verb}下{name}了吗",
                f"麻烦帮我{verb}下{name}呗",
                f"{name}给我{verb}一下嘛",
                f"把{name}{verb}了吧",
            ):
                yield "positive", text, target, action


def matches_advice(expected, action, members, inventory):
    """Score the proposed action even when the isolated scorer returns executed=false."""
    _, _, target, goal = expected
    if goal == "no":
        return action in {"hold", "keep", "clarify", "help_request", "text_request", "unsupported", "read"}
    registered = set(inventory)
    wanted = registered if target == "*" else {target}
    return (goal in {"turn_on", "turn_off"} and action == goal and bool(wanted) and wanted <= registered
            and len(members) == len(wanted) and set(members) == wanted)
