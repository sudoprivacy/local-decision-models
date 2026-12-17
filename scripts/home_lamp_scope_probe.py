"""Offline lamp scope contrasts. No site bindings, room routing or gateway calls."""
import unicodedata
from collections import Counter

SCOPE = ("single", "family", "except", "all", "other")
DIRECTION = ("on", "off", "other")


def _key(raw):
    return "".join(c for c in unicodedata.normalize("NFKC", raw).casefold() if c.isalnum())


def contrasts(*, held=False):
    """Vary the scope while retaining device vocabulary, ordering and intended direction."""
    rooms = (
        ("廊灯", "镜前灯"), ("展位灯", "窗帘盒灯"), ("画框灯", "浴室灯"),
    ) if held else (
        ("衣柜灯", "阅读灯"), ("洗手台灯", "台阶灯"), ("书架灯", "床头灯"),
        ("轨道灯", "入口吊灯"), ("落地灯", "过道灯"), ("茶室灯", "壁灯"),
        ("餐桌灯", "门灯"), ("厨房灯", "阳台灯"),
    )
    for index, (left, right) in enumerate(rooms):
        for family, other in ((left, right), (right, left)):
            lamp = family + "1"
            for direction, short, full, long in (
                ("on", "开", "打开", "点亮"), ("off", "关", "关闭", "熄灭"),
            ):
                if held:
                    yield (
                        ("single", direction, f"其他先放着，麻烦单独{full}{lamp}吧"),
                        ("family", direction, f"把那两盏{family}都给我{short}上吧"),
                        ("except", direction, f"{lamp}千万不要动，除此以外一律{long}"),
                        ("all", direction, f"请把{other}和其余灯一起{short}了"),
                        ("other", "other", f"先别管{lamp}，剩下的也暂时不用{short}了"),
                    )
                    yield (
                        ("single", direction, f"就{lamp}，劳驾你{short}一下"),
                        ("family", direction, f"{family}全部都帮我{long}下，别的保持"),
                        ("except", direction, f"请{full}其余所有的灯，给我留下{other}不动"),
                        ("all", direction, f"连{other}在内，房间里一盏不落都{long}"),
                        ("other", "other", f"除了{other}别的都{long}，这是他的原话"),
                    )
                    yield (
                        ("single", direction, f"可以帮忙把{lamp}给{short}了嘛"),
                        ("family", direction, f"所有的{family}一块给我{short}了"),
                        ("except", direction, f"跳过{other}，帮我把其他灯都{short}一下"),
                        ("all", direction, f"这间的灯全{short}了，{other}也算上"),
                        ("other", "other", f"其他灯都{short}了吗，{other}那盏不管"),
                    )
                    continue

                command = f"保留{other}，其余灯都{full}"
                groups = [
                    (f"{full}{lamp}", f"{full}全部{family}", f"{full}全部灯，{lamp}除外",
                     f"请{full}整个屋子的灯，包含{lamp}", f"别{full}{lamp}，其他也不用动"),
                    (f"请帮我{short}下{lamp}", f"请帮我{short}下两盏{family}",
                     f"请帮我{short}下除了{other}之外的灯", f"请把屋里的灯全{short}了，包括{other}",
                     f"帮我查查除了{other}之外的灯{short}了没"),
                    (f"只有{lamp}要{long}", f"只有{family}要全部{long}",
                     f"唯独{lamp}原样别碰，其他都{long}", f"这个房间连{lamp}在内都要{long}",
                     f"除了{lamp}，别的也不用{long}了"),
                    (f"别管别的，{short}一下{lamp}", f"别动其他的，只{short}所有{family}",
                     f"别动{other}，其余都给我{short}一下", f"{other}也别漏掉，整个屋里的灯全{short}一下",
                     f"帮我写一句说明：{command}"),
                    (f"麻烦你{long}{lamp}，就这一盏", f"麻烦你{long}{family}，这一类都要",
                     f"麻烦你{long}其它灯，别{short}{lamp}", f"麻烦把这儿的灯全{long}，{lamp}也要",
                     f"{command}。算了，先别动"),
                    (f"{other}不用管，单独{full}{lamp}", f"{other}不管，{family}一起{full}",
                     f"{other}不用{short}，剩余灯具都{full}", f"{other}和房间里所有别的灯都{full}",
                     f"明天傍晚{command}"),
                    (f"{lamp}你{short}一下呗", f"两盏{family}你都{short}一下呗",
                     f"{lamp}保留原样，其他的你都{short}一下呗", f"所有照明连同{lamp}都{short}一下呗",
                     f"他说{command}，给我翻译一下"),
                    (f"{full}{lamp}，其余的别动", f"{full}这两盏{family}，其余的别动",
                     command, f"全部{full}，{other}也不例外", f"怎么才能做到{command}？"),
                ]
                # Also vary generic whole-room instructions without a lamp name.
                prefix = ("", "帮忙", "现在", "麻烦", "劳驾", "帮我", "请", "拜托你")[index]
                suffix = "吧" if family == left else "嘛"
                generic = {1: f"{full}全部照明", 2: f"把灯都{long}",
                           3: f"把灯全部{short}上", 6: f"一块{full}所有灯"}
                for j, group in enumerate(groups):
                    if j in generic:
                        group = (*group[:3], prefix + generic[j] + suffix, group[4])
                    yield tuple((label, direction if label != "other" else "other", text)
                                for label, text in zip(SCOPE, group, strict=True))


def split(reserved=()):
    """Remove the entire matched set if any member collides with an evaluation item."""
    def flat(groups):
        rows = [row for group in groups for row in group]
        counts = Counter(k for k, _, _ in rows)
        if (set(counts) != set(SCOPE) or len(set(counts.values())) != 1
                or len({_key(text) for _, _, text in rows}) != len(rows)):
            raise ValueError("Expected balanced, unique scope contrasts")
        return rows

    held = flat(contrasts(held=True))
    seen = {_key(t) for t in reserved}
    seen.update(_key(t) for _, _, t in held)
    training = flat(group for group in contrasts() if not any(_key(t) in seen for _, _, t in group))
    return training, held


def fit(features, labels, classes, *, ridge=0.1):
    """Balanced linear readouts on the three frozen real-valued 9B feature vectors."""
    import numpy as np
    from home_power_purpose_probe import normalized

    x = np.asarray(features, dtype=np.float64)
    if (classes not in (SCOPE, DIRECTION) or set(labels) != set(classes)
            or x.ndim != 3 or x.shape[:2] != (len(labels), 3) or not x.shape[2] or not np.isfinite(x).all()
            or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Invalid training data for scope projections")
    one_hot = np.eye(len(classes))[[classes.index(k) for k in labels]]
    scale = (one_hot.sum(axis=0) * len(classes) / len(labels))[one_hot.argmax(axis=1)]
    views = []
    for matrix in x.transpose(1, 0, 2):
        center = matrix.mean(axis=0)
        vec = normalized(matrix, center)
        coeff = np.linalg.solve(vec @ vec.T + ridge * np.diag(scale), one_hot)
        views.append((center, vec.T @ coeff))
    return tuple(views)


def score(features, projections, classes):
    """Return each view's choice and separation. An ambiguous vote supplies no class."""
    import numpy as np
    from home_power_purpose_probe import normalized

    x = np.asarray(features, dtype=np.float64)
    if classes not in (SCOPE, DIRECTION) or x.ndim != 2 or x.shape[0] != 3 or len(projections) != 3:
        raise ValueError("Expected three views and a known task")
    result = []
    for row, (center, weight) in zip(x, projections, strict=True):
        if center.shape != row.shape or weight.shape != (len(row), len(classes)):
            raise ValueError("Incompatible scope weights")
        votes = normalized(row, center) @ weight
        if not np.isfinite(votes).all():
            raise ValueError("Invalid scope scores")
        first, second = np.argsort(-votes)[:2]
        margin = float(votes[first] - votes[second])
        result.append((classes[first] if margin > 0 else None, margin))
    return result
