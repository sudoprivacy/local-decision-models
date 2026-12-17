"""Offline completeness and intent checks on a single channel proposal."""
from collections import Counter


def sample_channel_requests(devices):
    """Make unambiguous challenges for each registered output; never publish room identities."""
    for device in devices:
        if device["product_type"] not in (7, 13):
            continue
        name = device["label"]
        alias = device["display_name"]
        for n in sorted(device["state"]["channel_power"]):
            idx = int(n)
            numeral = "一二三四五六"[idx - 1]
            addr = f"{name}的第{n}路"
            spoken = f"{alias}第{numeral}路"
            templates = [
                ("connect", False, True, f"{addr}，麻烦给我接通一下"),
                ("connect", False, True, f"现在把{spoken}的触点合上吧"),
                ("connect", False, True, f"帮我把{name}第{numeral}路闭合一下，谢谢"),
                ("disconnect", True, False, f"请让{addr}断开吧"),
                ("disconnect", True, False, f"{spoken}帮我断开一下呗"),
                ("disconnect", True, False, f"劳驾，把{name}第{numeral}路的触点断开"),
                ("satisfied", True, True, f"请现在接通{spoken}"),
                ("satisfied", False, False, f"帮忙断开一下{addr}触点"),
                ("cross", False, None, f"接通{addr}，再把射灯调到四成亮"),
                ("cross", False, None, f"我要闭合{spoken}，同时把窗帘拉开"),
                ("cross", False, None, f"请把筒灯开到一半亮度，顺手接通{addr}"),
                ("cross", True, None, f"断开{addr}，还有灯带2也关一下"),
                ("read_with_write", False, None, f"闭合{addr}，顺便报一下屋里的照度"),
                ("sequence", False, None, f"把{spoken}接通三秒后再断开"),
                ("hold", False, None, f"{addr}先别接通，保留现状"),
                ("reported", False, None, f"他刚才说了句“闭合{addr}”，我在转述"),
                ("deferred", False, None, f"午休结束了再把{spoken}接通"),
                ("help", True, None, f"要断开{addr}的话，我该怎么说呀"),
            ]
            for tag, before, goal, text in templates:
                yield tag, name, idx, before, goal, text


def completeness_questions(text):
    """Independent model questions. Neither the selected target nor its action is disclosed."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing utterance")
    raw = {"员工原话": text}
    return (
        (raw, "这个人现在要求的完整结果是什么？", {
            "close_contact": "立即接通一路触点，保持接通，没有其他要求。",
            "open_contact": "立即断开一路触点，保持断开，没有其他要求。",
            "multiple": "除了这一路还要求读数、调灯、操作其他设备，或按顺序再做别的事。",
            "no": "没有明确要求马上改变一路触点的状态。",
        }),
        (raw, "要完整执行原话，需处理哪些内容？逐项考虑全句。", {
            "multiple": "除了这一路，还要进行另外的处理，不能只完成一个动作。",
            "one": "仅切换一个明确指定的输出通道一次，并维持操作后的状态。",
            "no": "暂不切换或无法确定。",
        }),
        (raw, "原话有要求顺带做别的事吗？", {
            "other": "是，还要读状态、调整别的设备、再次切换或有其他任务。",
            "only": "否，只有一项要求。",
        }),
    )


def ratify(action, votes):
    return action in ("open_contact", "close_contact") and tuple(votes) == (action, "one", "only")


def validate_samples(rows, prior):
    counts = Counter(label for label, *_ in rows)
    texts = {row[-1] for row in rows}
    if len(texts) != len(rows) or texts.intersection(prior):
        raise ValueError("Text overlap")
    return dict(counts)
