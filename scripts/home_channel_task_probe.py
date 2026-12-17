"""Learn a veto for incomplete contact proposals from frozen 9B features, offline only."""

from home_power_speech_probe import fit as fit_balanced
from home_power_speech_probe import flags_reported, margins


def _pairs(held):
    if held:
        names = ("控制箱丁的第六路", "壁控模块丙第3路", "输出板戊的第二路", "继电器己第4路")
    else:
        names = ("北门面板的第一路", "阁楼继电器第2路", "排风控制器3的第1路", "六键开关5第三路",
                 "储物间控制板的第4路", "沙发边开关第2路", "餐厅继电器的第二路", "双联开关甲第1路")
    for addr in names:
        for action, reverse in (("闭合", "断开"), ("断开", "接通")):
            command = action + addr
            tail = addr + action
            if held:
                yield from (
                    (f"{command}一下行吗", f"{command}后去读一下传感器的数据"),
                    (f"立刻{command}就行", f"{command}并调低吊灯亮度"),
                    (f"把{tail}，不用恢复", f"把{tail}，数到五再恢复原来那样"),
                    (f"现在需要{command}", f"朋友发来一条消息让我{command}"),
                    (f"劳烦把{tail}了", f"我该用什么词才能{command}"),
                    (f"麻烦你把{tail}，别处保持", f"把{tail}，旁边的电机也要启动"),
                    (f"只要{command}就好了", f"请记录，用来演示的命令是{command}"),
                    (f"请立即{command}，就这样", f"下个月再{command}吧"),
                    (f"我想叫你把{tail}了", f"取消{command}这个安排"),
                    (f"给我{command}呗", f"既要{command}，又要把所有灯调暖些"),
                )
            else:
                yield from (
                    (command, f"{command}，随后把灯带打开"),
                    (f"把{tail}", f"把{tail}再{reverse}"),
                    (f"请{command}", f"请{command}，再让窗帘合上"),
                    (f"帮我把{tail}吧", f"帮我把{tail}吧，顶灯设到30%"),
                    (f"{command}，谢谢", f"{command}，再查查房间亮度"),
                    (f"麻烦你{command}", f"先开空调，然后{command}"),
                    (f"能不能{command}？", f"讲讲如何{command}？"),
                    (f"让{tail}一下", f"让{tail}，三秒后切回去"),
                    (f"只需{command}", f"天黑再{command}"),
                    (f"{command}，其他不用管", f"{command}，另外再动一下隔壁那路"),
                    (f"{command}以后保持这个状态", f"{command}以后再恢复"),
                    (f"别改灯光，就{command}", f"调亮灯光之后{command}"),
                    (f"现在帮我{command}吧", f"他们之前说过要{command}"),
                    (f"我要你{command}", f"写个说明，标题是{command}"),
                    (f"{addr}给我{action}一下", f"{addr}暂时不要{action}"),
                    (f"就把{tail}，不用动纱帘", f"把{tail}，顺带关上纱帘"),
                )


def samples(reserved=()):
    """Reject accidental overlap instead of using field expressions as training data."""
    result = []
    seen = set(reserved)
    for held in (False, True):
        rows = []
        for pair in _pairs(held):
            for label, utterance in zip(("single", "other"), pair, strict=True):
                if utterance in seen:
                    raise ValueError("Non-disjoint channel contrast")
                seen.add(utterance)
                rows.append((label, utterance))
        result.append(rows)
    return tuple(result)


def fit(features, labels):
    encoding = {"single": "direct", "other": "relay"}
    return fit_balanced(features, [encoding[tag] for tag in labels])


def reject_one_step(features, readouts):
    return flags_reported(margins(features, readouts))


def load_channel_views(paths, digests):
    """Load the three pinned projections in purpose, last-token, mean-token order."""
    import numpy as np
    from pack_power_attribution import read_view

    if len(paths) != 3 or len(digests) != 3 or len(set(digests)) != 3:
        raise ValueError("Expected three distinct pinned contact views")
    result = []
    for path, digest in zip(paths, digests, strict=True):
        center, weight = read_view(path, digest)
        for array in (center, weight):
            if array.shape != (4096,) or array.dtype != np.float64 or not np.isfinite(array).all():
                raise ValueError("Invalid contact projection")
            array.setflags(write=False)
        if not np.any(weight):
            raise ValueError("Empty contact projection")
        result.append((center, weight))
    return tuple(result)


def review_channel_advice(proposal, captured, readouts):
    """May abstain from one channel proposal, but never supplies a target or action."""
    if proposal["action"] not in ("close_contact", "open_contact") or not proposal.get("room_contact"):
        return proposal
    if (proposal.get("mode") != "advice" or proposal.get("executed") is not False
            or proposal.get("target") in (None, "group") or proposal.get("members")
            or len(captured) != 1 or captured[0].shape != (3, 4096)):
        raise ValueError("Expected one unexecuted proposal and a matching purpose feature")
    if not reject_one_step(captured[0], readouts):
        return proposal
    return {**{k: proposal[k] for k in ("mode", "model", "observed_at", "executed", "inference_ms")},
            "target": None, "action": "clarify"}
