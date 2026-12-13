"""Shadow-score the requested power of each registered lamp and the curtain position."""

from itertools import chain


def questions(text, names, curtain, *, reverse=False):
    if not text.strip() or not names or len(set(names)) != len(names) or curtain in names:
        raise ValueError("Expected distinct named devices and a nonempty request")
    room = {"员工原话": text, "灯具": list(names), "窗帘": curtain}
    power_options = {"on": "要求打开这一盏", "off": "要求关闭这一盏", "keep": "这盏保持原样"}
    positions = {"close": "完全合上", "half": "开到一半", "open": "完全打开",
                 "keep": "窗帘保持原样", "other": "另一位置、相对移动或不确定"}
    coverage = {"now": "原话要求现在执行，且所有要求都能办完",
                "defer": "询问、描述、取消或安排将来，此刻不执行",
                "unsupported": "有额外动作、目标或数值超出这些设备和能力"}
    specs = [({**room, "待判断的单灯": name}, "只看点名的这一盏，包括所属组和排除项。原话要求它的电源怎么变？", power_options)
             for name in names]
    specs.append((room, "就这幅窗帘而言，这一次要求的最终位置是哪一个？", positions))
    specs.append((room, "灯可分别开、关，窗帘可全开、半开、全关。对照原话，这套能力能完整执行当前请求吗？", coverage))
    if reverse:
        return [(state, prompt, dict(reversed(options.items()))) for state, prompt, options in specs]
    return specs


def decide(scorer, text, names, curtain, *, reverse=False, adapter="default"):
    specs = questions(text, names, curtain, reverse=reverse)
    votes, ms = scorer.option_votes(specs, adapter)
    return interpret(votes, names, curtain, ms)


def interpret(votes, names, curtain, ms):
    *lights, position, coverage = votes
    if len(lights) != len(names):
        raise ValueError("Missing device predictions")
    proposed = {}
    if coverage == "now" and position != "other":
        proposed = {name: value for name, value in chain(zip(names, lights, strict=True), [(curtain, position)])
                    if value != "keep"}
    return proposed, dict(lights=lights, position=position, coverage=coverage, elapsed_ms=ms)


def score_plan_pair(scorer, text, names, curtain, adapter, *, pack_orders=False):
    if not pack_orders:
        first, a = decide(scorer, text, names, curtain, adapter=adapter)
        second, b = decide(scorer, text, names, curtain, reverse=True, adapter=adapter)
        return first, second, a["elapsed_ms"] + b["elapsed_ms"]

    forward = questions(text, names, curtain)
    reverse = questions(text, names, curtain, reverse=True)
    n = len(names)
    # With four lamps the two lamp batches are unchanged. Both two-question
    # tails can share the third forward. Each answer retains its own option order.
    specs = forward[:n] + reverse[:n] + forward[n:] + reverse[n:]
    votes, elapsed = scorer.option_votes(specs, adapter)
    votes = list(votes)
    if len(votes) != len(specs):
        raise ValueError("Incomplete paired plan votes")
    first, _ = interpret(votes[:n] + votes[2*n:2*n+2], names, curtain, elapsed)
    second, _ = interpret(votes[n:2*n] + votes[2*n+2:], names, curtain, elapsed)
    return first, second, elapsed


def inventory_advice(scorer, text, room, adapter, *, pack_orders=False, joint_fixtures=False):
    from home_inventory_plan import room_targets

    lamps, curtain = room_targets(room)
    curtain_row, = (r for r in room["devices"] if r["label"] == curtain)
    curtain_name = curtain_row.get("display_name") or curtain
    names = list(lamps.values())
    if joint_fixtures:
        from home_fixture_plan import score_fixtures

        direct, reverse, elapsed = score_fixtures(scorer, text, names, curtain_name, adapter)
    else:
        direct, reverse, elapsed = score_plan_pair(scorer, text, names, curtain_name, adapter, pack_orders=pack_orders)
    steps = []
    if direct == reverse:
        for goal in ("off", "on"):
            labels = sorted(label for label, name in lamps.items() if direct.get(name) == goal)
            if labels:
                steps.append({"targets": "room_lamps", "labels": labels, "goal": goal == "on"})
        if curtain_name in direct:
            position = {"close": 0, "half": 50, "open": 100}[direct[curtain_name]]
            steps.append({"targets": "room_curtains", "labels": [curtain], "goal": position})
    return {"mode": "advice", "model": "home-decision-9b", "executed": False, "steps": steps,
            "inference_ms": elapsed, "observed_at": room["observed_at"],
            "target": "room" if steps else None, "action": "propose_plan" if steps else "clarify"}
