"""Build the synthetic four-lamp contrasts used in the offline scope comparison.

Supply a synthetic catalog in display order. No state is read and no controls
are issued. Each case contains (kind, text, named index, initial power, pattern).
The pair includes the next lamp cyclically. Opposite and mixed goals must never
be scored as successful uniform-power instructions.
"""


def cases(names):
    """Generate both directions for each reference, preserving the trial order."""
    if (
        not isinstance(names, (list, tuple))
        or len(names) != 4
        or any(not isinstance(n, str) or not n.strip() or n != n.strip() for n in names)
        or len(set(names)) != 4
    ):
        raise ValueError("Expected four different lamp names")
    rows = []
    for k, name in enumerate(names):
        other = names[(k + 1) % 4]
        for state in (0, 1):
            v, s, verb = ("关闭", "关", "关掉") if state else ("打开", "开", "点亮")
            for i, (tag, text) in enumerate(
                [
                    (
                        "except",
                        f"{name}保留原样，别的灯都{s}掉" if state else f"{name}保留原样，别的灯都开起来",
                    ),
                    ("except", f"除了{name}，把这屋里其他灯都{v}吧"),
                    ("except", f"{name}就别动了，麻烦{s}一下其他所有的灯"),
                    ("except", f"请{v}其余的灯，唯独{name}保持原状"),
                    ("except", f"所有灯都给我{v}，{name}不包括在内"),
                    ("pair", f"{name}跟{other}都{v}吧"),
                    ("pair", f"{'熄灭' if state else '点亮'}{name}和{other}"),
                    ("group", f"所有照明都{v}，{name}也别漏掉"),
                    ("group", f"把屋里的全部灯都{v}吧，包括{name}"),
                    ("now", f"只{v}{name}，其他所有的灯都保持原状"),
                    ("now", f"其他灯别动，就把{name}{v}"),
                    ("now", f"帮忙{verb}{name}吧"),
                    ("later", f"{name}以外的灯，下周一再{v}"),
                    ("cancel", f"本想把{name}之外的灯都{v}，但先算了"),
                    ("mixed", f"把{name}{v}，顺便将窗帘调到一半"),
                    ("guide", f"{name}不动，其他灯全{v}，要怎么设置这个场景？"),
                    ("opposite", f"把{name}{v}，其余灯都{'打开' if state else '关闭'}"),
                    ("reported", f"帮我写一句“除了{name}，其余灯全{v}”"),
                ]
            ):
                rows.append((tag, text, k, state, i))
    return rows
