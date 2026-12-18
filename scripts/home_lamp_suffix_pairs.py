"""Frozen lamp-object contrasts where the speaker names the fixture last."""

from home_spoken_pause_probe import _identity

TRAIN = ("门廊壁灯8", "北卧灯带17", "试衣间筒灯", "过厅阅读灯", "楼道景观灯",
         "展示柜内灯", "储藏室吸顶灯", "过门感应地灯")
HELD = ("户外壁灯3", "厨房条灯5", "前厅展示灯", "茶室落地灯", "水池射灯", "小院阅读灯")

_FIT = (
    "把{part}给我{v}了吧，就那盏{lamp}", "{part}先{v}了吧，我指{lamp}",
    "麻烦把{part}{v}了，操作的是{lamp}", "来，{w}{part}，设备选{lamp}",
    "帮我{w}{part}，是{lamp}那盏", "{part}能不能{v}一下，说的是{lamp}",
)
_TEST = (
    "请把{part}{v}一下吧，我说的那盏是{lamp}", "{w}{part}就行，只选{lamp}",
    "麻烦你把{part}给{v}了，就{lamp}哈", "{part}现在给我{v}一下，选的是{lamp}",
    "先{w}{part}行不行，指{lamp}", "把{part}{v}了好吗，说的就是{lamp}",
)
_POWER = ("电源", "照明开关", "总电源", "主灯电源")
_FEATURE = ("按键音", "断电记忆", "音乐联动", "开机提醒", "计时器", "亮度同步", "自动休眠", "电量显示")
_UNSEEN = ("开关提示音", "彩光联动", "时间显示", "省电提醒", "按键反馈", "色彩同步")


def contrasts(held):
    names, forms, options = (HELD, _TEST, _UNSEEN) if held else (TRAIN, _FIT, _FEATURE)
    for i, lamp in enumerate(names):
        for j, form in enumerate(forms):
            for v, w in (("开", "打开"), ("关", "关闭")):
                for tag, pool in (("power", _POWER), ("feature", options)):
                    part = pool[(i + j) % len(pool)]
                    yield tag, form.format(lamp=lamp, part=part, v=v, w=w), lamp


def split(reserved, names):
    texts = {_identity(raw) for raw in reserved}
    fixtures = {_identity(lamp) for lamp in names}
    for name in TRAIN + HELD:
        key = _identity(name)
        if not key or key in fixtures:
            raise ValueError("Fixture already used")
        fixtures.add(key)
    groups = tuple(contrasts(False)), tuple(contrasts(True))
    for rows in groups:
        for _, raw, name in rows:
            key = _identity(raw)
            if not key or key in texts or raw.count(name) != 1 or raw.split(name)[1] not in ("", "哈", "那盏"):
                raise ValueError("Duplicate or invalid example")
            texts.add(key)
    return groups
