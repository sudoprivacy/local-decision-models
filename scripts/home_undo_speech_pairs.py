"""Separate, synthetic speech-act pairs for the independent decision experiment."""

PAIRS = (
    ("review_restore", "把小满灯调成上次操作以前的开关状态吧", "question", "把小满灯调成上次操作以前的开关状态需要怎么弄"),
    ("review_restore", "替我把送电那一下收回来", "question", "送电那一下收回来是什么意思"),
    ("review_restore", "要撤回刚才那步开灯，你现在就帮我做", "question", "要撤回刚才那步开灯，我该怎么做"),
    ("review_restore", "烦请倒回上一回按开关之前", "hold", "不用倒回上一回按开关之前了"),
    ("review_restore", "别解释流程，撤掉最晚那次灯控", "question", "解释一下撤掉最晚那次灯控的流程"),
    ("turn_on", "不用还原，直接点亮白芷灯", "hold", "等我回来，再点亮白芷灯"),
    ("turn_off", "开灯那次就不查了，熄掉小满灯吧", "review_restore", "先查开灯那次，把小满灯回到当时的原状"),
    ("turn_off", "即使原本就是开的，现在也给白芷灯断电", "review_restore", "白芷灯原本是开是关都行，回滚到调过之前"),
    ("turn_on", "把白芷灯点亮就行，原记录不用管", "question", "要是我说把白芷灯点亮，系统怎么处理"),
    ("turn_off", "别等下班了，这就给小满灯熄灯", "hold", "等下班才给小满灯熄灯"),
    ("review_restore", "上一回关灯撤不撤？我决定了，撤", "hold", "上一回关灯撤不撤？让我想想"),
    ("question", "上一回怎么还原的，跟我说一声", "review_restore", "上一回那盏你帮我还原一下"),
    ("turn_on", "我明白怎样开灯了，现在替我把小满灯打开", "question", "我还不明白怎样开小满灯，可否讲一遍"),
    ("turn_off", "麻烦现在让白芷灯不再发亮，可以吗", "question", "白芷灯不再发亮时，是关掉了吗"),
    ("hold", "我刚说的开灯先压着，不要执行", "turn_on", "我刚说的开灯现在执行吧，就开白芷灯"),
    ("hold", "现在不需要退回最近的开关动作", "review_restore", "现在就需要退回最近的开关动作"),
)


def cases():
    return [(text, kind) for a, x, b, y in PAIRS for text, kind in ((x, a), (y, b))]
