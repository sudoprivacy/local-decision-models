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


def delegated_and_direct():
    """New paraphrases with a fixed target, plus unrelated, non-executable uses of the same text."""
    for long, verb, suffix in (("关掉", "关", "off"), ("打开", "开", "on")):
        for kind, noun in (("strip", "灯带"), ("all", "灯")):
            command = f"{long}全部{noun}"
            for instruction in (
                f"劳烦把这里所有的{noun}都{long}一下",
                f"{noun}都给我{verb}上吧",
                f"可以请你帮忙{long}屋里所有的{noun}吗",
                f"{command}，这就执行",
                f"不用等人，直接把{noun}都{long}",
                f"全屋的{noun}，一并帮我{long}吧",
                f"能把所有的{noun}给{long}吗",
                f"所有{noun}，现在都{verb}一下",
            ):
                yield f"{kind}_{suffix}", instruction
            for indirect in (
                f"替我跟值班员说下{command}",
                f"给小吴留个言，麻烦他{command}",
                f"请人过来{command}吧",
                f"转达一下我的意思，让保安把所有{noun}都{long}",
                f"要发给主管的是这句话——{command}",
                f"替我拟个通知，让大伙儿{command}",
                f"就把{command}这句话念一遍",
                f"复述给他们听，{command}",
                f"同事让我{command}，我该回什么",
                f"别人说的{command}到底是什么意思",
                f"我是在举例子，比如{command}",
                f"你会怎么回答「{command}」这个请求",
                f"别照做，解释一下{command}这几个字",
                f"等保洁走了再{command}",
                f"先确认所有的{noun}是不是都{verb}了",
                f"你先别{command}，听我说完",
            ):
                yield "no", indirect
