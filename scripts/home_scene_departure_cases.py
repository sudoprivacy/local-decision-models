"""Contrast immediate scene requests with delayed and non-execution variants in offline evaluation."""

from collections import Counter


def departure_cases(titles):
    """Keep an entire phrase, including what sounds like a valid command, inside each foil."""
    requests = (
        "我先走了，帮忙执行{}吧", "我要回去啦，请运行{}",
        "我们准备撤了，麻烦启动一下{}", "都收拾好了，帮我把{}跑一下",
        "散会了，执行{}", "我这边结束了，现在可以帮我启动{}吗",
        "到点了，给我运行一下{}吧", "可以走了，麻烦你执行一下{}好吗",
    )
    variants = (
        ("now", "{}"),
        ("later", "{}，等我到家以后再做"),
        ("later", "{}，明天这个时间再做"),
        ("other", "小吴刚才说的是“{}”"),
        ("other", "{}，算了，先不要动"),
        ("other", "请替我发一句“{}”"),
        ("other", "{}，但要保留灯光不变"),
        ("other", "有人问“{}”这句话会做什么"),
    )
    titles = tuple(titles)
    if not titles or any(not isinstance(t, str) or not t.strip() for t in titles) or len(set(titles)) != len(titles):
        raise ValueError("Expected distinct registered titles")
    for name in titles:
        for i, template in enumerate(requests):
            request = template.format(name)
            for j, (label, variant) in enumerate(variants):
                yield name, i, j, label, variant.format(request)


def departure_audit(cases, records):
    """Only flag disagreements for study. A flag can neither create nor change an operation."""
    from compare_scene_timing import classify

    cases, records = list(cases), list(records)
    if not cases or len(cases) != len(records):
        raise ValueError("Missing scene results")
    groups = Counter()
    result = Counter()
    for n, ((title, i, j, goal, raw), row) in enumerate(zip(cases, records, strict=True)):
        if (row["index"] != n or row["selected_title"] != title or raw.count(title) != 1
                or (title, i, j) in groups or goal not in ("now", "later", "other")):
            raise ValueError("Mismatched or repeated scene result")
        groups[title, i, j] += 1
        outcome = classify(row, row["timing"])
        if row["route"] == "run_scene" and row["purpose"] == "operate":
            outcome = "direct"
        result[goal, outcome] += 1
    return result
