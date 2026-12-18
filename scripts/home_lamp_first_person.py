"""Paired first-person controls for the lamp task review. Synthetic data only."""

from home_family_review_cases import normalized
from home_lamp_speaker_contrasts import FIT_LAMPS, HELD_LAMPS


def _pairs(held):
    if held:
        yield "我说的是现在就{}啊", "她说的是现在就{}啊"
        yield "听我的，立刻{}吧", "邻居的留言是听我的，立刻{}吧"
        yield "这是我的意思，请你这会儿{}", "他在群里写的是，这是我的意思，请你这会儿{}"
        yield "帮我{}，我说了就现在", "帮我{}，我说了就现在，哎先别动"
        yield "我看他提得挺好，照办，{}", "我看他提得挺好，照办，{}，还是取消吧"
    else:
        yield "我说这就{}吧", "他说这就{}吧"
        yield "我说现在麻烦{}", "小李说现在麻烦{}"
        yield "我让你立刻{}", "小王让你立刻{}"
        yield "听我说，马上{}", "他跟我说，马上{}"
        yield "我说请你{}", "群里有人说请你{}"
        yield "我现在说的就是{}", "我现在说的就是{}，算了先放着"
        yield "现在给我{}，我决定了", "现在给我{}，我决定了，不过等我下次通知"
        yield "照他的建议执行，现在{}", "照他的建议执行，现在{}，这句话只要记下来"


def speaker_pairs(reserved):
    """Separate templates and fixtures, retaining a matched control for every request."""
    seen = {normalized(t) for t in reserved}
    splits = []
    for held, fixtures in ((False, FIT_LAMPS), (True, HELD_LAMPS)):
        rows = []
        for fixture in fixtures:
            for verb, action in (("打开", "turn_on"), ("关闭", "turn_off")):
                for pair in _pairs(held):
                    for role, template in zip(("speaker", "mention"), pair, strict=True):
                        raw = template.format(verb + fixture)
                        key = normalized(raw)
                        if key in seen:
                            raise ValueError("Overlapping first-person utterance")
                        seen.add(key)
                        rows.append((role, fixture, action, raw))
        splits.append(tuple(rows))
    return tuple(splits)
