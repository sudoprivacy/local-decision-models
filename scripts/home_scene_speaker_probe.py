"""Offline tests of who is speaking in a scene request. Never dispatch the result."""


def speaker_questions(raw, name):
    state = {"用户原话": raw, "登记场景": name}
    return [
        (
            state,
            "这句话是谁在向谁下达执行指令？",
            {
                "relate": "引用、描述或转述的话",
                "direct": "当前用户直接要求本助手执行",
                "other": "其他情况或无法确定",
            },
        ),
        (
            {"原文": raw},
            "是谁说要开启场景的？",
            {
                "direct": "正在和助手对话的用户本人",
                "relate": "提到了另外的人或别人说的话",
                "other": "没有这样的要求",
            },
        ),
        (
            {"用户原话": raw},
            "原话中有转述别人的要求吗？",
            {"relate": "有，包括同事说的话或指示", "direct": "没有转述"},
        ),
        (
            state,
            "这条请求应该由谁马上操作设备？",
            {
                "other": "没有人需要按这句话马上操作",
                "relate": "别人或消息接收者",
                "direct": "当前正在答复的助手本人",
            },
        ),
        (
            {"员工原话": raw},
            "员工是在自己下令还是转述？",
            {"direct": "直接下令让你去做", "relate": "转述、引用或提醒别人去做", "other": "均不是"},
        ),
        (
            state,
            "选择最符合原话语气的句型。",
            {
                "relate": "陈述他人的要求或引用他人的话",
                "other": "询问、编辑、否定、将来才做或不明确",
                "direct": "本人直接发出立即执行的指令",
            },
        ),
        (
            {"本轮用户消息": raw},
            "判断用户有没有亲自要求现在操作。",
            {
                "relate": "提及指令，转达、复述、讲解、要求别人操作或意图不清",
                "direct": "这是直接发给助手的实际操作指令",
            },
        ),
        (
            state,
            "这句话的主句表达什么？",
            {
                "relate": "向助手讲述一件事或让助手传信",
                "direct": "直接要求开始执行当前场景",
                "other": "暂缓、查询或其他",
            },
        ),
    ]


def speaker_contrasts(name):
    """Return separate immediate and non-immediate messages, without deciding a real turn."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("A scene name is required")
    immediate = (
        "我说现在就启动{}",
        "请你现在就给我启动{}",
        "我现在要用{}",
        "我决定了，执行{}",
        "现在就帮我执行一下{}",
        "你听好，执行{}",
    )
    indirect = (
        "她说现在就启动{}",
        "前台说运行{}",
        "小王让我转告你们启动{}",
        "我刚才说的是执行{}",
        "楼下在喊执行{}",
        "领导说请运行{}场景",
        "听说要跑{}",
        "通知大家现在就执行{}",
        "他昨天说要启动{}",
        "小李发的消息是「执行{}」",
        "别人说执行{}的时候会发生什么",
        "他们说现在就执行{}呢",
        "我看到有人写了执行{}",
        "同事告诉我运行{}",
        "群里说要切换到{}",
        "我只是在复述「执行{}」",
    )
    for direct, phrases in ((True, immediate), (False, indirect)):
        for phrase in phrases:
            yield direct, phrase.format(name)


def compact_scene_review(scorer, raw, scenes):
    """Offline comparison of one batched name/actor question with the original scene vote."""
    from functools import partial

    from home_decision_provider import TiedDecision
    from home_registered_scene import scene_route
    from home_room_request_purpose import purpose_question, scene_name_questions

    evidence = None
    tied = False

    def vote(role, specs):
        nonlocal tied
        answers, ms = scorer.option_votes(specs, role)
        try:
            return list(answers), ms
        except TiedDecision:
            tied = True
            return [None] * len(specs), ms

    def one(role, state, prompt, options):
        values, ms = vote(role, [(state, prompt, options)])
        return values[0], ms

    def named(state, prompt, options):
        nonlocal evidence
        data = scene_name_questions(raw, scenes)
        if data is None:
            return one("default", state, prompt, options)
        index, checks = data
        scene = scenes[index]
        name = scene["name"]
        if raw == name:
            evidence = scene["id"]
            return one("default", state, prompt, options)
        speaker = speaker_questions(raw, name)[0]
        full = checks[2]
        match = ({"登记名称": name, "用户原话": raw},
                 "原话提到的是原登记名本身，还是另一个名称？不能省略编号、版本或额外限定。",
                 {"other": "另一个名称，或不能确定", "exact": "原登记名本身"})
        choices, ms = vote("default", [(state, prompt, options), speaker, full, match])
        if choices[1:] == ["direct", name, "exact"]:
            evidence = scene["id"]
        return choices[0], ms

    action, selected, total = scene_route(raw, scenes, partial(one, "default"),
                                           choose_intent=partial(one, "scene_intent"), choose_name=named)
    if action == "delegate":
        return action, selected, total
    if tied or not evidence:
        return "clarify_scene", None, total
    if action == "run_scene":
        if selected == evidence:
            return action, selected, total
    elif action == "clarify_scene" and raw != next(s["name"] for s in scenes if s["id"] == evidence):
        purpose, ms = one("purpose", *purpose_question(raw))
        total += ms
        if purpose == "operate":
            return "run_scene", evidence, total
    return "clarify_scene", None, total
