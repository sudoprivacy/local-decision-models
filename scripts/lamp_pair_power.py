"""Jointly score the requested power settings of two named lamps at a time."""

from itertools import product

STATES = {"+": "开", "-": "关", ".": "保持"}
CHOICES = tuple("".join(v) for v in product(STATES, repeat=2)) + ("outside",)
QUESTION = "现在对指定两盏灯分别要求什么？仅接受整句都属于本房间立即开关灯的委托。"


def question(text, names, pair, options=CHOICES):
    if len(names) != 4 or len(set(names)) != 4 or len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError("Expected four distinct lamps and two distinct indices")
    if any(type(i) is not int or i not in range(len(names)) for i in pair):
        raise ValueError("Invalid lamp index")
    first, second = (names[i] for i in pair)
    choices = [
        "整句不属于现在可完整办理的开关灯要求"
        if key == "outside"
        else f"{first}：{STATES[key[0]]}；{second}：{STATES[key[1]]}"
        for key in options
    ]
    return (
        {"原话": text, "房间灯具": names, "本题两盏": [first, second]},
        {"kind": "choice", "question": QUESTION, "options": choices},
    )


def combine(pairs, choices):
    votes = {}
    for pair, choice in zip(pairs, choices, strict=True):
        if choice is None or choice == "outside":
            return None
        if choice not in CHOICES:
            raise ValueError("Unknown joint choice")
        for index, value in zip(pair, choice, strict=True):
            if index in votes:
                raise ValueError("Lamp appears twice")
            votes[index] = value
    if set(votes) != set(range(4)):
        raise ValueError("Incomplete room")
    result = "".join(votes[i] for i in range(4))
    return result if result != "...." else None
