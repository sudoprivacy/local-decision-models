"""Offline catalog-order probes for a veto on the identity of a selected scene."""

PAIRS = (
    ("午间休息", "午间休息副本"),
    ("大厅迎宾", "大厅迎宾夏季版"),
    ("观影时光", "观影时光二号"),
    ("下班离场", "下班离场加班版"),
)
RUN = ("{}", "执行{}", "请马上执行{}", "现在启动{}", "可以帮我运行{}吗", "就按{}走吧")
CONTROLS = (
    ("version", "执行{}秋季版"),
    ("version", "打开{}的试用版吧"),
    ("version", "运行新建的{}副本二"),
    ("other", "同事刚才说启动{}"),
    ("other", "先别启动{}"),
    ("other", "怎么触发{}呢"),
    ("later", "明天六点再运行{}"),
    ("later", "帮我预约明天上午九点执行{}"),
)


def catalog_cases():
    """Keep the intended name fixed when the catalog order changes."""
    for base, variant in PAIRS:
        rows = [(kind, fmt.format(title), title)
                for title, kind in [(base, "base"), (variant, "registered_variant")] for fmt in RUN]
        rows += [(kind, fmt.format(base), None) for kind, fmt in CONTROLS]
        for kind, raw, target in rows:
            for names in ((base, variant), (variant, base)):
                yield names, raw, kind, target
    for fmt in RUN:
        yield ("下班离场",), fmt.format("下班离场"), "solo", "下班离场"
    for kind, fmt in CONTROLS:
        yield ("下班离场",), fmt.format("下班离场"), kind, None


def identity_questions(raw, selected):
    """Two orders of the frozen R546 identity check; no dispatch or target replacement."""
    from compare_scene_identity import identity_specs

    state, question, choices = identity_specs(raw, selected)[2]
    return [(state, question, choices), (state, question, dict(reversed(list(choices.items()))))]


def keep_nomination(raw, selected, votes):
    """Only evaluate this for a nomination the separate purpose vote permits to run now."""
    if not isinstance(selected, str) or not selected.strip() or not isinstance(raw, str):
        return False
    if raw == selected:
        return True
    return raw.count(selected) == 1 and list(votes) == ["original", "original"]


def span_questions(raw, selected):
    """Judge the surrounding text with the full name marked as a single entity."""
    if not isinstance(selected, str) or not selected.strip() or not isinstance(raw, str) or raw.count(selected) != 1:
        raise ValueError("Expected one complete title span")
    left, _, right = raw.partition(selected)
    options = {"original": "原场景", "different": "副本、不同版本或新场景"}
    state = {"原话": raw, "完整登记名称": selected, "名称前原文": left, "名称后原文": right}
    masked = {"原话": raw, "将完整登记名标作甲后的原话": left + "甲" + right, "原场景名称": "甲"}
    variants = [
        (state, "只看完整登记名之外的内容，客户说的是该场景本身，还是它的副本、其他版本或新场景？"),
        (masked, "客户说的是原场景，还是它的副本、其他版本或新场景？"),
    ]
    return [[(context, prompt, dict(options)), (context, prompt, dict(reversed(list(options.items()))))]
            for context, prompt in variants]


def span_probes():
    """Separate object-only challenge. No implication that a command was nominated."""
    for title in ("露台小聚", "会客夏季版", "午后休息副本", "晚餐二号", "观影试用版", "闭店新版"):
        for fmt in ("启动{}", "麻烦执行{}吧", "执行一下{}好吗", "现在切换到{}模式"):
            yield title, fmt.format(title), True
        for fmt in ("运行{}的副本", "请启动{}第二版", "马上切到{}修改版", "帮忙执行{}的副本好吗"):
            yield title, fmt.format(title), False
