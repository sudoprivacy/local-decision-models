"""Score the requested and retained members independently before proposing a lamp plan."""

from itertools import combinations


def questions(text, names, display):
    if len(names) != len(set(names)) or not names or set(display) != set(names):
        raise ValueError("Expected a nonempty, uniquely named inventory")
    specs = []
    for offset in range(0, len(names), 2):
        pair = names[offset:offset + 2]
        choices = {(): "这里列出的灯一个都不选"}
        for size in range(1, len(pair) + 1):
            for selected in combinations(pair, size):
                choices[selected] = "、".join(display[n] for n in selected)
        choices[None] = "没有明确要求现在做一项统一的开关操作"
        state = {"员工原话": text, "房间全部灯具": [display[n] for n in names],
                 "本题列出的灯": [display[n] for n in pair]}
        specs.append((state, "只看本题列出的灯。哪些是员工这次要实际开或关的？选全。", choices))
        specs.append((state, "只看本题列出的灯。这次哪些必须保持原来的开关状态？包括不属于操作对象的灯。选全。", choices))
    return specs


def resolve(names, votes):
    votes = list(votes)
    if len(votes) != 2 * ((len(names) + 1) // 2):
        raise ValueError("Incomplete paired model response")
    selected = set()
    for offset in range(0, len(names), 2):
        pair = names[offset:offset + 2]
        active, retained = votes[offset:offset + 2]
        if active is None or retained is None:
            return None
        a, b = set(active), set(retained)
        if a & b or a | b != set(pair):
            return None
        selected.update(a)
    return selected or None
