"""Offline contrasts for revoking a whole request versus excluding a particular light."""

from home_power_purpose_probe import lessons, unique


def contrasts():
    for i, name in enumerate(("过道灯", "灯箱", "画灯", "读书角的射灯", "地脚灯", "投影墙灯带", "起居室主灯", "阁楼顶灯")):
        for label, verb, short, opposite in (("on", "打开", "开", "关"), ("off", "关上", "关", "开")):
            clause = (f"{name}照旧，余下的全{verb}", f"暂时保留{name}，别的都给我{verb}",
                      f"撇开{name}，其他灯统统{short}", f"先把其他灯都{verb}，唯独{name}别动")[i % 4]
            for raw in (clause, f"我说的是{clause}，就现在", f"{name}保持原来那样，别的全{short}了",
                        f"都给我{verb}吧，{name}就不要动了", f"先别全{short}，{clause}",
                        f"我没说要把它们全{opposite}，我要你{clause}", f"先别动{name}，剩余每一盏都{short}起来",
                        f"你听错了，不用等了，{clause}", f"别搞反了，要求是{clause}，只让这一盏维持原样"):
                yield label, raw
            for raw in (f"没叫你{clause}，所有灯原样保留", f"我可没让你{clause}，全都不要碰",
                        f"先别{clause}，所有的都先不要变", f"我不是说要{clause}，都不许动",
                        f"我之前提了{clause}，这次不要做", f"{clause}……等下，全都别动了",
                        f"没有要{clause}的意思，全部保持现状", f"别{short}任何一盏，包括{name}",
                        f"包括{name}在内，灯一律不要{verb}", f"我撤回{clause}这句话，先不操作"):
                yield "hold", raw
            for raw in (f"他要求{clause}，帮我改一改这句话", f"先教我怎样做到{clause}",
                        f"等我下楼了再{clause}", f"请问{name}现在是{short}的吗"):
                yield "other", raw


def unseen():
    # Independent labels, names, clauses and turn constructions for the second probe.
    for name in ("一号化妆灯", "吧台吊灯", "卧室夜灯", "门边的那道灯带", "玩具柜灯", "琴房的灯"):
        for label, verb, short in (("on", "点亮", "开"), ("off", "熄掉", "关")):
            scope = f"{name}除外，其余照明全部{verb}"
            for raw in (f"就这么办吧，{scope}", f"现在给我{short}其他所有灯，唯独留下{name}啊",
                        f"该{short}的都{short}了吧，跳过{name}", f"算了，别再拖，{scope}",
                        f"我只说{name}维持现状呀，另外几盏你还得给我{short}了"):
                yield label, raw
            for raw in (f"我根本没讲过{scope}，暂时一盏也别碰", f"{scope}，哎，我收回，还是不折腾了",
                        f"别照‘{scope}’这句话动灯", f"无论是{name}还是别的灯，现在哪盏都不许{short}",
                        f"你是不是听成了{scope}？我让你什么也别改"):
                yield "hold", raw
            for raw in (f"‘{scope}’怎么用语音设置呢", f"等小孩睡了以后{scope}", f"翻译成日语：{scope}"):
                yield "other", raw


def training_split(held):
    excluded = {raw for _, _, raw in held}
    return [(label, raw) for label, raw in unique([*lessons(), *contrasts()]) if raw not in excluded]
