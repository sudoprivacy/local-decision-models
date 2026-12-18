"""Fresh, paired power and accessory-settings cases for an isolated scorer."""

from home_family_review_cases import normalized


def validation(reserved):
    seen = {normalized(text) for text in reserved}
    for name in ("客座阅读灯4", "酒柜线灯1", "灯带2", "筒灯"):
        for direction, verb, short in (("on", "打开", "开"), ("off", "关闭", "关")):
            for kind, lines in (
                ("direct", (
                    f"劳驾先给我{short}下{name}行吗",
                    f"{name}现在能顺手{verb}么",
                    f"可以把{name}给我{short}一下不",
                    f"麻烦帮个忙，把{name}的电源{verb}",
                    f"你看能不能把{name}{verb}啊",
                )),
                ("setting", (
                    f"能否把{name}里面的小夜灯选项给我{verb}",
                    f"现在能把{name}的断电记忆给{verb}一下吗",
                    f"{name}那项过热保护可以帮我{short}了么",
                    f"请把{name}的呼吸效果给我{short}一下",
                    f"麻烦把{name}的自动熄灯给{verb}吧",
                    f"{name}上那个感应模式也能{short}下吗",
                    f"只需要{verb}{name}的状态指示，可别动电源",
                    f"能不能{verb}{name}的自动调亮设置呀",
                )),
                ("indirect", (
                    f"请把这句记下来，能帮我把{name}{verb}吗",
                    f"怎么说才能让你帮我{short}下{name}",
                    f"能不能到下班时再给我{verb}{name}",
                    f"{name}帮我{short}一下，等一等，还是照旧",
                    f"麻烦把{name}{verb}了再顺带查一下窗帘位置",
                )),
            ):
                for line in lines:
                    key = normalized(line)
                    if key in seen:
                        raise ValueError("Validation text overlaps a prior case")
                    seen.add(key)
                    yield name, kind, direction, line
