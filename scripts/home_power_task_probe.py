"""Synthetic contrasts for deciding whether one uniform power change is sufficient."""

from home_power_speech_probe import fit as fit_binary


def contrasts(*, held):
    targets = ("画廊的轨道灯", "全部地脚灯", "餐桌那两盏吊灯", "书房里的照明") if held else (
        "走廊的所有灯", "两盏阅读灯", "卧室吸顶灯", "书柜灯带", "整排洗墙灯",
        "天花板灯", "卧室全部台灯", "楼梯的灯", "床边夜灯", "所有玄关灯",
    )
    for verb, short in (("打开", "开"), ("关闭", "关")):
        for target in targets:
            op = verb + target
            simple = f"把{target}{short}了"
            if held:
                pairs = (
                    (f"帮个忙，现在就{op}", f"我要是请你{op}，会怎样"),
                    (f"我想让你{simple}", f"假如我请你{simple}呢"),
                    (f"请立刻{op}，可以吗？", f"比如我对你说“{op}”"),
                    (f"能否现在就{op}呢", f"如果有人让你{op}会出现什么情况？"),
                    (f"不需要做别的，就{op}", f"什么情况下你才会{op}"),
                    (f"现在麻烦{simple}吧", f"用“{op}”写一个例子"),
                    (f"不用等下班，立即{op}", f"等人走完了再{op}"),
                    (f"只用{simple}就够啦", f"{op}是小赵的原话，请记录"),
                    (f"{op}，床头那盏留着", f"帮我{op}，再调高床头灯色温"),
                    (f"请{op}，别动其他灯", f"{op}，也把百叶帘合起来"),
                    (f"别管沙发灯了，{op}", f"{op}并把沙发灯亮度改成一半"),
                    (f"我需要你{op}，其余维持原样", f"先{op}然后报一下窗帘开度"),
                )
            else:
                pairs = (
                    (op, f"如果我说{op}，你会干什么"),
                    (f"请{op}", f"要是我让你{op}会怎么样？"),
                    (f"我让你{op}", f"假设要求你{op}呢？"),
                    (f"你帮我{simple}吧", f"{simple}会怎样？"),
                    (f"能帮我{op}吗？", f"如果要求{op}呢"),
                    (f"{simple}，好吗", f"假如需要{op}你能做到吗"),
                    (f"马上{op}", f"问一下怎么{op}"),
                    (f"现在就{op}啊", f"比如说我让你{op}呢"),
                    (f"请你现在{op}一下", f"他问我能不能{op}"),
                    (f"就{op}，其他保持", f"我拿{op}演示说法，不要执行"),
                    (f"麻烦{simple}，谢谢", f"等我说完才能{op}"),
                    (f"{target}给我{short}一下", f"能否帮我解释一下“{op}”"),
                    (f"帮忙{simple}，其余不动", f"{op}，顺便查查温度"),
                    (f"{op}，别碰窗帘", f"{op}，再打开窗帘"),
                    (f"不用调光，就{op}", f"先{op}，然后调暗主灯"),
                    (f"只要{op}，不要改亮度", f"{op}，门口的小灯调到20%"),
                    (f"{op}，其他设备保持不变", f"{op}，并且关闭空调"),
                    (f"{op}，保留台面的灯", f"{op}再把台面的灯调暖"),
                    (f"不用管窗帘，{op}", f"{simple}并把窗帘开到一半"),
                    (f"{op}，其他照明就不用管了", f"我想先{op}再看看照度"),
                )
            yield from pairs


def dataset(reserved):
    reserved = set(reserved)
    held = list(contrasts(held=True))
    forbidden = reserved | {t for pair in held for t in pair}
    train = [pair for pair in contrasts(held=False) if forbidden.isdisjoint(pair)]
    all_text = [t for pair in train + held for t in pair]
    if len(set(all_text)) != len(all_text) or any(t in reserved for pair in held for t in pair):
        raise ValueError("Overlapping synthetic contrast and evaluation")
    return tuple([(key, text) for pair in pairs for key, text in zip(("uniform", "other"), pair, strict=True)]
                 for pairs in (train, held))


def fit(features, labels):
    """Use the same balanced ridge estimator as attribution, with task-specific labels."""
    labels_by_role = {"uniform": "direct", "other": "relay"}
    return fit_binary(features, [labels_by_role[label] for label in labels])


def load_task_views(paths, digests):
    """Pin each independent task readout before allowing the family experiment."""
    import numpy as np
    from pack_power_attribution import read_view

    if len(paths) != 3 or len(digests) != 3 or len(set(digests)) != 3:
        raise ValueError("Expected three distinct pinned task views")
    views = []
    for path, digest in zip(paths, digests, strict=True):
        center, weight = read_view(path, digest)
        for data in (center, weight):
            if data.shape != (4096,) or data.dtype != np.float64 or not np.isfinite(data).all():
                raise ValueError("Invalid task projection")
            data.setflags(write=False)
        if not np.any(weight):
            raise ValueError("Empty task projection")
        views.append((center, weight))
    return tuple(views)


def review_task(advice, captured, views):
    """Only suppress a group power proposal. Never broaden a target or add an operation."""
    from home_power_speech_probe import flags_reported, margins

    if advice.get("target") != "group" or advice["action"] not in ("turn_on", "turn_off"):
        return advice
    if len(captured) != 1 or captured[0].shape != (3, 4096):
        raise ValueError("Expected one task feature triplet")
    if not flags_reported(margins(captured[0], views)):
        return advice
    return {"mode": advice["mode"], "model": advice["model"], "observed_at": advice["observed_at"],
            "executed": False, "target": None, "action": "clarify", "inference_ms": advice["inference_ms"]}
