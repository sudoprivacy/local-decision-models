"""Unseen paired spoken requests for offline, non-actuating room regression."""


def speech(names):
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError("Expected four distinct names")
    for i, a in enumerate(names):
        b = names[(i + 1) % len(names)]
        for op, verb in (("turn_on", "打开"), ("turn_off", "关掉")):
            yield "one", f"能劳烦你现在帮我把{a}{verb}么", op, (a,)
            yield "two", f"就这两个，{a}还有{b}，替我{verb}吧", op, (a, b)
            yield "quoted", f"人家让我{verb}{a}跟{b}，我该怎么做呀", None, ()
            yield "quoted", f"同事让我把{a}{verb}，能教教我么", None, ()
            yield "mixed", f"先{verb}{a}，窗帘也得放到五成", None, ()
            yield "mixed", f"窗帘拉到一半，另外顺手把{a}和{b}{verb}", None, ()
            yield "defer", f"我走以后你再{verb}{a}跟{b}，还没走呢", None, ()
            yield "deny", f"我没要你{verb}{a}的意思，还是保持原来的样子", None, ()
