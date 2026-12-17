"""Pair colloquial single-lamp requests with interruptions. Offline diagnostics only."""

from home_spoken_pause_probe import _identity

TRAIN_NAMES = ("琴房灯", "茶桌灯", "台阶灯", "雨棚灯", "车位灯", "沙发灯", "门廊灯", "走道灯")
TEST_NAMES = ("绘图灯", "更衣室灯", "过道灯", "展示柜灯")


def pairs(*, held=False):
    """Keep the same object, direction and particle on both sides where possible."""
    for name in (TEST_NAMES if held else TRAIN_NAMES):
        for verb, full in (("开", "打开"), ("关", "关掉")):
            if held:
                yield f"麻烦把那边的{name}给{verb}了呗", f"麻烦把那边的{name}给{verb}了呗，等一下，别动"
                yield f"那个{name}你{full}就行啦", f"那个{name}你{full}就行啦，唉先算了"
                yield f"请{full}{name}呗", f"请{full}{name}呗，刚说的收回"
                yield f"{name}就给我{verb}了吧", f"{name}就给我{verb}了吧，不，别{verb}"
                yield f"把{name}{verb}一下好嘛", f"可别把{name}{verb}一下啊"
                yield f"现在可以{full}{name}了呀", f"现在别{full}{name}了呀"
                yield f"刚说的等等不算了，{name}给我{verb}了呗", f"{name}给我{verb}了呗，等等，先不弄了"
                yield f"色温保持原样，{full}{name}就行呀", f"先别动色温，{name}也不用{verb}了呀"
                continue
            yield f"这盏{name}给{verb}了呗", f"这盏{name}给{verb}了呗，算了先别动"
            yield f"那边的{name}{full}就行", f"那边的{name}{full}就行，等等，不用了"
            yield f"{name}帮忙{verb}了呗", f"{name}帮忙{verb}了呗，等下，先别{verb}"
            yield f"给我{full}{name}嘛", f"先别给我{full}{name}嘛"
            yield f"就{name}给{verb}上吧", f"就{name}给{verb}上吧，撤回这句"
            yield f"那个{name}请{verb}一下啦", f"那个{name}先不要{verb}啦"
            yield f"别等了，{full}{name}呗", f"等一下，别急着{full}{name}啊"
            yield f"别调亮度，{name}{verb}了就好", f"别调亮度，{name}也别{verb}了"


def dataset(reserved=()):
    """Fail on any normalized overlap rather than changing the frozen evaluation."""
    seen = {_identity(text) for text in reserved}

    def collect(held):
        result = []
        for pair in pairs(held=held):
            for label, text in zip(("operate", "pause"), pair, strict=True):
                key = _identity(text)
                if not key or key in seen:
                    raise ValueError("Overlapping colloquial pause contrast")
                seen.add(key)
                result.append((label, text))
        return result

    return collect(False), collect(True)
