"""Offline contrasts for a property left unchanged and a withdrawn stop request."""

from home_spoken_pause_probe import _identity


def pairs(*, held=False):
    """Each pair has one current power goal and one explicit hold of that power goal."""
    names = ("柜台壁灯", "客房筒灯", "收银灯", "圆桌吊灯") if held else (
        "廊下灯", "前厅主灯", "指示牌灯", "储藏室灯", "洗手台灯", "窗边灯带", "阳台壁灯", "更衣镜灯",
    )
    for lamp in names:
        for v, w in (("开", "打开"), ("关", "关掉")):
            if held:
                yield f"{w}{lamp}就成，不必动它的色温", f"{w}{lamp}就成，还是别{v}了"
                yield f"请把{lamp}{v}了，不需要再调光", f"请把{lamp}{v}了，不对，不需要{v}了"
                yield f"先等等那句作废，给我{w}{lamp}", f"给我{w}{lamp}这句作废，先等等"
                yield f"不等了啊，{lamp}{v}上呗", f"再等一会儿啊，先不{v}{lamp}了"
                continue
            yield f"请{w}{lamp}，不必调亮度", f"请{w}{lamp}，不必了，别{v}"
            yield f"先把{lamp}{v}了，色温不用动", f"先把{lamp}{v}了，算了，开关不用动"
            yield f"给我把{lamp}{v}了吧，不用改颜色", f"给我把{lamp}{v}了吧，算了不用改了"
            yield f"只{w}{lamp}，不要切换模式", f"本来想{w}{lamp}，现在不要了"
            yield f"刚才说等会儿那句取消，现在{w}{lamp}", f"刚才说{w}{lamp}那句取消，现在等会儿"
            yield f"收回刚才的暂停，帮我{w}{lamp}呗", f"帮我{w}{lamp}呗，收回刚才那句话"
            yield f"不必再等了，{lamp}给{v}上", f"原来说{lamp}给{v}上，不必了"
            yield f"我说先别{v}是刚才，现在{w}{lamp}", f"我说{w}{lamp}是刚才，现在先别{v}"


def split(reserved=()):
    seen = {_identity(text) for text in reserved}

    def rows(held):
        result = []
        for op, pause in pairs(held=held):
            for label, text in (("operate", op), ("pause", pause)):
                key = _identity(text)
                if not key or key in seen:
                    raise ValueError("Overlapping pause contrast")
                result.append((label, text))
                seen.add(key)
        return result

    return rows(False), rows(True)
