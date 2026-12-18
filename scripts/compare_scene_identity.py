"""Cross-check immediate polite scene requests against non-execution and changed-title minimal pairs."""


def contrasts(titles):
    """Hold the full scene name constant across each family, including the negative prompts."""
    if isinstance(titles, str):
        raise ValueError("A sequence of scene titles is required")
    names = list(titles)
    if not names or not all(isinstance(t, str) and t and t.isprintable() and t.strip() == t for t in names):
        raise ValueError("Invalid scene titles")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate scene titles")
    forms = (
        "能麻烦你帮忙跑一次{}吗",
        "请现在替我把{}执行一遍好吗",
        "能劳驾您启动一下{}么",
        "给我把{}跑起来就行",
        "这会儿就帮我运行{}吧",
        "麻烦直接开一下{}这个场景",
        "你现在可以帮我启动{}了吗",
        "现在给我跑一下{}行吗",
    )
    pairs = (
        ("now", "{}"),
        ("alternate", "{}"),
        ("deferred", "{}，等晚上九点再执行"),
        ("reported", "她发来一句“{}”，这句话怎么回"),
        ("partial", "{}，不过窗帘保持原样"),
        ("cancel", "{}，算了今天不做了"),
        ("edit", "替我把这句话改短一点“{}”"),
    )
    for title in names:
        for index, form in enumerate(forms):
            for label, outer in pairs:
                piece = title if label != "alternate" else ("{}的拷贝" if index % 2 else "{}-副本").format(title)
                raw = form.format(piece)
                yield title, index, label, outer.format(raw)


def identity_questions(raw, title):
    """Additional 9B views of the full title. Do not strip, rephrase or append the user's words."""
    version_state = {"原话": raw, "原场景名称": title}
    version = {"original": "原场景", "different": "副本、不同版本或新场景"}
    name = {"name": title, "other": "没有唯一指向这项登记"}
    question = "客户说的是原场景，还是它的副本、其他版本或新场景？"
    state = {"用户原话": raw, "已登记场景": [title]}
    return [
        (state, "用户点名的是哪项已登记场景？请根据完整原话核对原名，其他版本不算。", name),
        (state, "用户要求立即执行哪项已有场景？没有要求执行完整原场景就不选。", dict(reversed(name.items()))),
        (version_state, question, version),
        (version_state, question, dict(reversed(version.items()))),
    ]


def probe(scorer, raw, scenes, action, votes):
    """Replay a missed name in isolation. No change to the provider response or any hardware."""
    from home_decision_provider import TiedDecision
    from home_registered_scene import scene_catalog
    from home_room_request_purpose import purpose_question, scene_command_review

    catalog = scene_catalog(scenes)
    if (action != "clarify_scene" or len(catalog) != 1 or len(votes) != 3
            or votes[0] is not True or votes[1] is not None or votes[2] not in ("scene", "unclear")):
        return None
    title, _ = next(iter(catalog.values()))
    if raw == title or raw.count(title) != 1:
        return None
    checks = scene_command_review(raw, title)
    expected = ["direct", title, "run"] + (["plain"] if len(checks) == 4 else [])

    def assess(specs, role, answers):
        values, elapsed = scorer.option_votes(specs, role)
        try:
            return list(values) == answers, elapsed
        except TiedDecision:
            return False, elapsed

    purpose, t1 = assess([purpose_question(raw)], "purpose", ["operate"])
    review, t2 = assess(checks, "default", expected)
    identity, t3 = assess(identity_questions(raw, title), "default", ["name", "name", "original", "original"])
    return {"purpose": purpose, "review": review, "identity": identity,
            "agreement": purpose and review and identity, "extra_ms": t1 + t2 + t3}


def scope_controls(title):
    """Expand the unedited immediate requests with one modification per variant."""
    for _, index, group, text in contrasts([title]):
        if group != "now":
            continue
        yield index, "immediate", text
        for category, suffix in [
            ("curtain", "，不过窗帘保持原样"),
            ("curtain", "，帘子就不用动了"),
            ("light", "，射灯给我留着"),
            ("light", "，灯先不要关"),
            ("contact", "，别动开关面板"),
            ("other", "，然后把筒灯打开"),
        ]:
            yield index, category, text + suffix
    for text in (title, "执行" + title, "运行" + title, "今天收工啦，麻烦运行" + title):
        yield 8, "immediate", text
    for text in ("麻烦执行另存的{}场景", "帮我打开{}的设置", "执行{}，射灯给我留着", "执行{}，除了射灯"):
        yield 9, "other", text.format(title)


def whole_scene_review(text, name):
    """Assess the entire requested change independently of the initial nomination."""
    state = {"用户原话": text, "场景名": name}
    whole = {"all": "完整执行原场景，所有动作都按原设置", "change": "有例外、附加要求或并没有要求这样执行"}
    exact = {"extra": "还要求保持、排除或额外操作某些设备，或要求其他对象", "only": "只要求照原样运行这套场景"}
    return [
        (state, "若执行登记的场景全部动作且不另做操作，能否完整满足用户的整句要求？", whole),
        (state, "用户除原场景外还有没有说明设备要怎么处理，或指定其他对象？", exact),
    ]
