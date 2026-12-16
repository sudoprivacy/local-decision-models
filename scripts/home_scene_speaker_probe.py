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
