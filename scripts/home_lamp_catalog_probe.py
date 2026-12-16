"""Offline scope diagnostic. These questions cannot produce a device command."""

from home_room_selection import catalog_families as families
from home_room_selection import family_scope_questions as questions

__all__ = ["contrasts", "families", "questions"]


def contrasts():
    """Return test inputs paired with exact scope labels, not executable operations."""
    for kind, other, spare in (("壁灯", "吸顶灯", "床头灯"), ("吊灯", "台灯", "落地灯"),
                               ("轨道灯", "镜前灯", "夜灯")):
        a, b = kind + "1", kind + "2"
        registered = [a, other, b, spare]
        for names in (registered, registered[::-1]):
            for key, phrases in (
                ("family", [f"把所有{kind}关一下", f"打开全部{kind}", f"{kind}全都给我点亮吧",
                            f"帮忙把这两盏{kind}关了", f"只开{kind}，别的不用动", f"把{a}跟{b}都关了",
                            f"除了{other}和{spare}，其余都打开", f"{other}和{spare}保留，其他灯关掉"]),
                ("room", ["灯都开起来吧", "所有灯给我关上", "整屋的照明全打开", "全屋熄灯吧"]),
                ("other", [f"只开{a}", f"关掉{b}", f"除了{kind}别的都打开", f"{kind}别动，其他灯都关了",
                           f"关{a}开{b}", f"把{kind}调暗点", f"所有{kind}开着吗", f"怎么打开全部{kind}",
                           f"明天再关所有{kind}", f"先不要开{kind}", f"别把所有灯都给关了", f"给我抄一遍打开全部{kind}"]),
            ):
                for raw in phrases:
                    yield names, raw, key
