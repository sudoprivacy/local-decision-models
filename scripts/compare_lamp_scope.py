"""Compare model-selected power scopes. Offline only, no actuation or prompt matching."""

from time import perf_counter

from home_room_selection import group_scope_question
from lamp_reference_partitions import paired_questions, score_views


def scope_questions(text, names):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("No employee message")
    if not 2 <= len(names) <= 13 or len(set(names)) != len(names):
        raise ValueError("Expected distinct room lamps")
    inventory = {"员工原话": text, "登记照明": list(names)}
    return {
        "baseline": group_scope_question(text, False),
        "count": (inventory,
                  "按整句话，用户要同时改变多盏灯的开关，还是只改一盏或另有要求？只看需要操作的灯，不计要保留的灯。",
                  {"group": "现在对两盏或更多灯统一开或关，包括指定一类、点名多盏和排除某些灯后操作其余",
                   "other": "只需操作一盏灯，没有要求现在操作，或整句话不能只靠同时开关多盏灯完成"}),
        "task": (inventory, "如果严格照办，需要对哪些灯做什么？整句话只能选一项。",
                 {"group": "同一个开关动作，作用于两盏或更多灯。保留某盏不动时也要考虑剩下的灯",
                  "single": "只开或关一盏灯。其他都不需要改变",
                  "mixed": "多项目标，各自需要不同操作，或有未登记的对象",
                  "other": "没有要求此刻操作灯具电源，或只操作别的属性、设备"}),
    }


def compare(scorer, text, names):
    votes = {}
    for name, (state, question, choices) in scope_questions(text, names).items():
        result, ms = scorer.choose(state, {"question": question, "options": list(choices.values())},
                                  list(choices), require_full_input=True)
        votes[name] = {"choice": result, "ms": ms}
    start = perf_counter()
    replies = scorer.partition_infer(paired_questions(text, names))
    complete = score_views(text, names, replies)
    votes["joint"] = {**complete, "ms": round(1000 * (perf_counter() - start), 2)}
    return votes


def held_out(names):
    """Change the actual target while retaining references to both lamps in the sentence."""
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError("Expected a four-light contrast set")
    for i, x in enumerate(names):
        y = names[(i + 1) % 4]
        for verb, sign, inverse in [("点亮", "+", "熄掉"), ("熄掉", "-", "点亮")]:
            cases = [
                ("both", f"我说的是两处，{x}还有{y}，麻烦都{verb}", (x, y)),
                ("both", f"能不能顺手帮我{verb}{y}跟{x}呀", (x, y)),
                ("except", f"其余的灯你都给{verb}吧，唯独{x}我自己来", set(names) - {x}),
                ("except", f"让{x}和{y}继续这样，把剩下那两盏{verb}", set(names) - {x, y}),
                ("one", f"{y}不用，单独帮我{verb}{x}", (x,)),
                ("one", f"现在{verb}{y}就好，别碰{x}", (y,)),
                ("one", f"我说{verb}{x}，不是{y}", (x,)),
                ("one", f"把{x}给{verb}吧，就那一个", (x,)),
                ("mixed", f"{x}{verb}，{y}要反过来，给我{inverse}", None),
                ("mixed", f"{verb}{y}之后再把{x}设为百分之六十亮度", None),
                ("mixed", f"{x}帮我{verb}，然后把遮光帘升到一半", None),
                ("unknown", f"{verb}{x}和天井的紫水晶花灯", None),
                ("pause", f"千万不要按刚说的{verb}{x}跟{y}，保持原样", None),
                ("delay", f"晚饭结束以后再{verb}{x}和{y}，眼下不用", None),
                ("explain", f"你说一下要在哪儿操作才能一起{verb}{x}跟{y}", None),
                ("quote", f"把这句话记到备忘录里——把{x}和{y}都{verb}", None),
            ]
            for kind, text, targets in cases:
                plan = None if targets is None else "".join(sign if n in targets else "." for n in names)
                yield kind, text, plan
