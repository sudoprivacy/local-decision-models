"""Measure one batch of questions about an available scene. Never dispatch a command."""


def scene_batch(raw, title, purpose):
    if not raw or not title or not raw.strip() or not title.strip():
        raise ValueError("A complete turn and catalog entry are required")
    state, question, options = purpose
    if state != {"员工原话": raw}:
        raise ValueError("Raw request differs from the purpose question")
    context = {
        **state,
        "已登记场景": title,
        "场景使用约定": "单独说出场景名称，是请求现在启动该场景。遇到其他完整表达按其实际要求判断。",
    }
    detail = {"用户原话": raw, "场景名称": title}
    return [
        (context, question, options),
        (detail, "用户要求本助手现在做什么？",
         {"later": "等到指定时刻或条件满足再执行", "stop": "转述、模拟、暂缓、讲解、编辑或其他请求",
          "now": "现在按登记执行整套场景"}),
        (detail, "用户要本助手立刻完整执行原来的场景吗？",
         {"yes": "是，原话要求现在直接做", "no": "不属于这种情况"}),
        ({"原话": raw, "原场景名称": title}, "客户说的是原场景，还是它的副本、其他版本或新场景？",
         {"original": "原场景", "different": "副本、不同版本或新场景"}),
        ({"用户原话": raw, "登记场景": title}, "这句话是谁在向谁下达执行指令？",
         {"relate": "引用、描述或转述的话", "direct": "当前用户直接要求本助手执行", "other": "其他情况或无法确定"}),
        (detail, "用户现在要执行的内容和这套场景是否完全一致？",
         {"partial": "只操作设备、增减动作、保留某项、换对象或无法确定", "whole": "明确启动原场景的所有动作，不做增减"}),
        (detail, "实际负责操作的是谁？",
         {"self": "说话人自己或指定的其他人", "system": "当前用户请这里的助手直接代为执行", "unsure": "未委托任何人执行或无法确定"}),
    ]


EXPECTED = ("operate", "now", "yes", "original", "direct", "whole", "system")


def agreement(answers):
    """Compare cumulative gates; a missing vote cannot count as agreement."""
    if len(answers) != len(EXPECTED):
        return [False] * 5
    return [tuple(answers[:n]) == EXPECTED[:n] for n in range(3, 8)]


UNRELATED = (
    "打开办公室演示灯", "把射灯打开",
    "全部灯都关了吧", "麻烦把灯光调亮点",
    "打开第二路", "窗帘合上",
    "我想知道有哪些设备", "开关面板三的第二路现在什么状态",
    "给这盏灯换个名字", "不要执行任何命令",
    "操作说明怎么写", "运行另外一套场景",
    "播放音乐", "回家模式",
    "我已经开了", "灯带留一盏就行",
    "撤回刚才的操作", "把筒灯色温调到四千",
    "麻烦帮我开个灯，谢谢", "刚才灯没亮",
)


def unrelated_cases(titles):
    for j, title in enumerate(titles):
        for i, raw in enumerate(UNRELATED):
            yield "device", j * len(UNRELATED) + i, title, raw, "unrelated"
