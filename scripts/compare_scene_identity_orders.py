"""Compare scene identity judgments offline, varying answer order and batch context."""

from statistics import median

from compare_scene_identity import GROUPS, TITLES, identity_specs

NEW_TITLES = ("花园夜读", "长廊迎客", "合家欢聚")
NEW_GROUPS = {
    "original": (
        "帮我执行一下{}吧", "请把{}启用，谢谢",
        "赶快启动{}", "按原计划执行{}就行",
        "能不能现在开一下{}？", "请你运行{}这个场景吧",
        "{}，马上安排起来", "切回{}，照旧",
        "马上跑原来的{}吧", "我现在就要运行{}",
        "启动原版{}吧", "执行一下{}好吗",
    ),
    "variant": (
        "现在就开{}的备份吧", "把{}的另一个版本执行一遍",
        "帮忙执行{}的副本好吗", "直接运行{}的复制版本",
        "请开下{}副本一号", "请帮我启动{}新版",
        "麻烦打开{}体验版", "切到{}夏天版",
        "运行{}的另一份", "启用已更改的{}",
        "我要运行的是{}的复制件", "请你执行{}的备用方案",
    ),
    "control": (
        "我说的不是执行{}", "等我走了再开{}",
        "他说的是现在执行{}", "请教一下如何启动{}",
        "他在群里说马上执行{}", "提醒我切到{}",
        "先切换{}然后把窗帘拉开", "下周五晚上再启动{}",
    ),
}
MODES = ("single", "pair", "detail")


def comparisons():
    """Yield the original measurements first, with the new phrases and names kept apart."""
    for part, groups, titles in (("before", GROUPS, TITLES), ("new", NEW_GROUPS, NEW_TITLES)):
        for group, phrases in groups.items():
            for i, phrase in enumerate(phrases):
                for j, title in enumerate(titles):
                    yield part, i, j, group, title, phrase.format(title)


def review_batches(raw, title, operation_options):
    """Run only for nominated scenes. Bare titles stay on their existing review path."""
    if raw == title:
        return {}
    state, question, options = identity_specs(raw, title)[2]
    pair = [(state, question, options), (state, question, dict(reversed(list(options.items()))))]
    detail = ({"员工原话": raw}, "员工指的是哪项具体操作？", operation_options)
    return {"single": pair[:1], "pair": pair, "detail": [detail, *pair]}


def retains(mode, votes):
    """A tie anywhere produces an empty vote sequence. Never add a new nomination."""
    count = {"single": 1, "pair": 2, "detail": 3}[mode]
    identity_votes = votes[1:] if mode == "detail" else votes
    return len(votes) == count and all(v == "original" for v in identity_votes)


def summarize(rows):
    """Count proposals and unresolved holds separately; reject incomplete evidence."""
    pending = dict(enumerate(comparisons()))
    times = {mode: [] for mode in MODES}
    results = {}
    for row in rows:
        expected = pending.pop(row["k"], None)
        if expected is None or expected[:4] != tuple(row[key] for key in ("part", "i", "j", "tag")):
            raise ValueError("Duplicate or inconsistent comparison")
        part, _, _, group, title, raw = expected
        nominated = row["route"] == "run_scene"
        if (row["purpose"] != "na") != nominated:
            raise ValueError("Inconsistent scene nomination")
        measured = nominated and title != raw
        for mode in MODES:
            entry = row[mode]
            if measured:
                if not isinstance(entry, list) or len(entry) != 2 or type(entry[0]) is not bool:
                    raise ValueError("Missing identity review")
                if type(entry[1]) not in (int, float) or not 0 <= entry[1] < float("inf"):
                    raise ValueError("Invalid latency")
                times[mode].append(entry[1])
            elif entry is not None:
                raise ValueError("Unexpected identity review")
        totals = results.setdefault(part, {}).setdefault(group, {"count": 0, "operate": {}, "hold": {}})
        totals["count"] += 1
        if row["purpose"] in ("operate", "hold"):
            bucket = totals[row["purpose"]]
            bucket["before"] = bucket.get("before", 0) + 1
            for mode in MODES:
                bucket[mode] = bucket.get(mode, 0) + int(not measured or row[mode][0])
    if pending:
        raise ValueError("Incomplete matrix")
    return results, {mode: median(ms) if ms else None for mode, ms in times.items()}
