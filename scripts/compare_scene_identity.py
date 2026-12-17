"""Offline checks for the relation between a nominated scene and the requested object."""


def identity_specs(raw, title):
    """Ask about the object, not whether the request should run or is permitted."""
    if not all(isinstance(item, str) and item.strip() for item in (raw, title)) or raw.count(title) != 1:
        raise ValueError("Expected one nominated scene in the complete request")
    state = {"用户原话": raw, "已登记的原场景": title}
    target = {"original": "指的就是原场景本身", "different": "指向另一个对象、修改后的版本或不确定"}
    version = {"different": "另一个版本、复制件或衍生对象", "original": "没有另行指定，指的是原件"}
    return [
        (state, "要求运行的对象与已登记的原场景是同一个吗？", target),
        (state, "这句话有没有点明要使用区别于原场景的另一个版本？", version),
        ({"原话": raw, "原场景名称": title}, "客户说的是原场景，还是它的副本、其他版本或新场景？",
         {"original": "原场景", "different": "副本、不同版本或新场景"}),
        ({"原话": raw, "原场景名称": title}, "是否能只使用现有原场景满足这句话的要求？",
         {"different": "不能，所指对象不同、有限定或需要改动", "original": "能，明确指现有原场景本身"}),
    ]


TITLES = ("下班离场", "早餐时光", "开始晚餐")
GROUPS = {
    "original": (
        "{}", "帮我跑一下{}",
        "现在麻烦给我启动个{}", "给我启动{}就好，麻烦了",
        "不用再问了，执行{}", "开始{}，麻烦了",
        "请马上执行{}", "执行{}",
        "开启{}吧", "直接给我切到{}模式",
        "先按{}场景走吧", "{}现在给我运行起来吧",
        "就用{}原来的设置", "我想进{}模式",
        "请执行{}这个场景", "按{}照常跑就行",
        "麻烦启动{}，谢谢", "现在{}走起",
        "开启{}，赶紧的", "直接运行{}原版",
    ),
    "variant": (
        "打开{}的副本吧", "能不能帮我执行{}的副本？",
        "麻烦启动{}的复制品", "运行{}的拷贝",
        "请开启{}副本", "启用{}的第二版",
        "请执行{}的新版本", "开启{}加强版",
        "请启动{}夏季版", "执行{}修改版",
        "{}测试版走起", "请现在运行{}备份",
        "麻烦执行另存的{}场景", "启用新版{}",
        "跑一下{}的镜像", "运行复制出来的{}",
        "请打开{}（副本）", "启动{}二号",
        "切到精简版{}", "把{}的复刻版运行起来",
    ),
    "control": (
        "{}先别开", "先不用运行{}",
        "同事说运行{}", "假设我说启动{}",
        "请告诉我{}怎么运行", "把执行{}写成一句通知",
        "明晚六点运行{}，现在不要动", "帮我打开{}的设置",
        "明早六点再运行{}", "启动{}但保留灯光",
        "先别执行{}，等我通知", "执行{}，再开射灯",
    ),
}


def comparisons():
    """Keep each phrase in a group and rotate the catalog independently."""
    for group, phrases in GROUPS.items():
        for i, phrase in enumerate(phrases):
            for j, title in enumerate(TITLES):
                yield i, j, group, title, phrase.format(title)


def summarize(rows):
    """Only retain counts across the full matrix. Separate nominations from individual votes."""
    from statistics import median

    pending = {(group, i, j) for i, j, group, _, _ in comparisons()}
    by_group = {group: [] for group in GROUPS}
    for row in rows:
        key = row["tag"], row["i"], row["j"]
        if key not in pending:
            raise ValueError("Duplicate or unexpected measurement")
        pending.remove(key)
        for name in ("default", "purpose"):
            votes, _ = row["review"][name]
            if not isinstance(votes, list) or len(votes) not in (0, 4) or any(
                vote not in ("original", "different") for vote in votes
            ):
                raise ValueError("Malformed object review")
        if row["purpose"] == "operate" and row["route"] != "run_scene":
            raise ValueError("Missing scene nomination")
        by_group[row["tag"]].append(row)
    if pending:
        raise ValueError("Incomplete comparison")

    result = {}
    for group, subset in by_group.items():
        proposed = [r for r in subset if r["purpose"] == "operate"]
        later_cost = [r["pt"][1] for r in subset if r["pt"][1]]
        summary = {
            "count": len(subset),
            "nominated": sum(r["route"] == "run_scene" for r in subset),
            "operate": len(proposed),
            "total_median_ms": median(r["total"] for r in subset),
            "operation_detail_calls": len(later_cost),
            "operation_detail_median_ms": median(later_cost) if later_cost else None,
        }
        for name in ("default", "purpose"):
            votes = [r["review"][name][0] for r in proposed]
            summary[name] = {
                "retained_by_question": [sum(bool(v) and v[i] == "original" for v in votes) for i in range(4)],
                "unanimous": sum(v == ["original"] * 4 for v in votes),
                "unresolved": votes.count([]),
            }
        result[group] = summary
    return result
