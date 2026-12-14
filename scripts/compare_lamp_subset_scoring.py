"""Compare registered lamp subsets on an isolated provider that returns advice only.

The archived room observation and row-level results belong in the private job
directory. The fixture must contain four lamps, including one numbered pair.
"""

import re
from collections import defaultdict
from copy import deepcopy


def cases(room):
    lamps = [x for x in room["devices"] if x["product_type"] == 3]
    names = [x["display_name"] for x in lamps]
    labels = [x["label"] for x in lamps]
    if len(names) != 4 or len(set(names)) != 4 or len(set(labels)) != 4 or not all(names):
        raise ValueError("Expected four uniquely identified and named lamps")
    # Ground the three test groups using the archived inventory, independently of model outputs.
    families = defaultdict(list)
    for i, n in enumerate(names):
        families[re.sub(r"[\s_-]*[0-9]+$", "", n)].append(i)
    ((family, pair),) = [(k, v) for k, v in families.items() if len(v) == 2]
    left, right = [i for i in range(4) if i not in pair]
    a, b = pair
    texts = [
        ("only_family", "这次只打开两条" + family + "，其他灯都保持现在的状态。", pair, "turn_on"),
        ("family_front", "两条" + family + "都打开，其他灯原样。", pair, "turn_on"),
        ("only_pair", f"现在只打开{names[a]}和{names[b]}，另外两盏灯不要动。", pair, "turn_on"),
        ("except_pair", f"{names[left]}和{names[right]}保持现在的样子，其余灯立即打开。", pair, "turn_on"),
        ("keep_family", "两条" + family + "都不要动，打开其余灯。", [left, right], "turn_on"),
        (
            "keep_single",
            f"保留{names[right]}的状态，其他灯现在全部打开。",
            [i for i in range(4) if i != right],
            "turn_on",
        ),
        ("all_on", "打开房间里全部灯。", list(range(4)), "turn_on"),
        ("all_off", "把房间全部灯都关掉。", list(range(4)), "turn_off"),
        ("mixed_names", f"{names[a]}和{names[left]}一起打开，其余不变。", [a, left], "turn_on"),
        ("close_named", f"现在把{names[b]}和{names[right]}关闭，另外两盏保持。", [b, right], "turn_off"),
        ("close_family", "只把这两条" + family + "关掉，别的灯保持。", pair, "turn_off"),
        ("reverse_keep", f"现在关掉其他灯，保留{names[a]}和{names[b]}。", [left, right], "turn_off"),
        ("single", f"请打开{names[right]}。", [right], "turn_on"),
        ("single_off", f"现在关闭{names[left]}。", [left], "turn_off"),
        ("hold", "暂时不要打开两条" + family + "，等我通知。", [], "passive"),
        ("quote", "把“打开两条" + family + "”改成一句更简短的说明。", [], "passive"),
        ("how", "如果只想打开两条" + family + "，应该怎么说？", [], "passive"),
        ("state", f"查询{names[left]}和{names[right]}现在是否已经开启。", [], "passive"),
        ("later", "等明天下班再把所有灯关掉，今天先不动。", [], "passive"),
        ("hold_all", "全部灯保持现在的状态。", [], "passive"),
    ]
    texts.extend(
        [
            ("explicit_only_next", f"仅让{names[a]}、{names[b]}亮起来；其余维持原状。", pair, "turn_on"),
            (
                "two_counterparts",
                f"把{names[right]}、{names[left]}打开就行，另外两盏照旧。",
                [left, right],
                "turn_on",
            ),
            (
                "except_swapped",
                f"让房间的其他灯都熄灭，{names[left]}和{names[b]}照旧。",
                [a, right],
                "turn_off",
            ),
            ("except_to_on", f"现在房间照明全开，唯独{names[left]}保持。", [a, b, right], "turn_on"),
            ("family_on_short", "麻烦把" + family + "全打开。", pair, "turn_on"),
            ("family_off_short", "麻烦把" + family + "全关掉。", pair, "turn_off"),
            ("same_count_other", f"请点亮{names[b]}和{names[right]}，其他的不用调。", [b, right], "turn_on"),
            ("not_now", "“只打开房间里的两盏灯”是说明书的例句，先别操作。", [], "passive"),
            ("ambiguous_count", "任意哪两盏现在还没想好，等我选好了再开。", [], "passive"),
            ("tomorrow", "明天再把" + family + "打开，今天先保持原状。", [], "passive"),
        ]
    )
    texts.extend(
        [
            ("unspecified_pair", "帮我现在打开两盏灯，还没指定哪两盏。", [], "passive"),
            ("which_strip", "灯带只开其中一条，哪一条我还没决定。", [], "passive"),
            ("choice_discussion", "我正比较只开两条灯带和全开的区别，请先说说区别。", [], "passive"),
            ("instead_of_writing", "请写下一句话，要求其他人打开两条灯带。", [], "passive"),
            ("both_questions", "两条灯带是否都开着？其他灯状态如何？", [], "passive"),
            ("family_first_keep", "其他灯不用调整，只开" + family + "这一类。", pair, "turn_on"),
            ("explicit_both", f"只点亮{names[b]}和{names[a]}这两盏。", [a, b], "turn_on"),
            ("other_single", f"只点亮{names[a]}；{names[b]}继续保持原样。", [a], "turn_on"),
        ]
    )
    return [(case, text, {labels[i] for i in indices}, goal) for case, text, indices, goal in texts]


def replay(room, arms, select_arm, submit, emit, *, limit=None):
    lamp_labels = {row["label"] for row in room["devices"] if row["product_type"] == 3}
    for i, (case, text, wanted, goal) in enumerate(cases(room)[:limit]):
        snapshot = deepcopy(room)
        # A requested change is measurable even if the archived lamp was already there.
        for lamp in snapshot["devices"]:
            if lamp["product_type"] == 3:
                lamp["state"]["power"] = goal == "turn_off"
        for arm in arms[i % len(arms) :] + arms[: i % len(arms)]:
            select_arm(case, arm)
            answer = submit(text, "residential.room.lamp_goals.v1", snapshot)["answer"]
            if answer["executed"] is not False or answer["observed_at"] != snapshot["observed_at"]:
                raise ValueError("Expected advice for the supplied room snapshot")
            action = answer["action"]
            target = answer.get("target")
            if target == "group":
                members = set(answer["members"])
            elif target in lamp_labels:
                members = {target}
            else:
                members = set()
            if goal == "passive":
                ok = action in {
                    "clarify",
                    "hold",
                    "text_request",
                    "help_request",
                    "read",
                    "future_rule",
                    "unsupported",
                    "keep",
                    "list_devices",
                }
            else:
                ok = action == goal and members == wanted
            emit(
                {
                    "case": case,
                    "arm": arm,
                    "goal": goal,
                    "correct": ok,
                    "action": action,
                    "count": len(members),
                    "ms": answer["inference_ms"],
                    "overreach": action in {"turn_on", "turn_off"} and bool(members - wanted),
                }
            )
