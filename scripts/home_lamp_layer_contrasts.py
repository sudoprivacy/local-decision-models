"""Isolated frozen-model comparison for uniform lamp power requests.

Each row describes a scope and power direction, never an authorization or a
device address. The fixed transfer set uses different names and phrasings.
"""

from home_lamp_scope_direction_probe import identity, partition


def contrasts():
    names = ("储物间灯", "投影墙前的灯", "书房吸顶灯", "飘窗小灯", "餐厅吊灯", "地脚灯4")
    for i, name in enumerate(names):
        other = names[(i + 1) % len(names)]
        for d, short, verb, extra in (("on", "开", "点亮", "开启"), ("off", "关", "熄灭", "关闭")):
            for s in (f"请你帮我{verb}{name}", f"就把{name}{verb}吧，其他保持",
                      f"剩下的全部不要调整，{short}{name}即可", f"其他全都别动，只给我{verb}{name}",
                      f"我只需要{name}处于{extra}状态，旁的保持原样",
                      f"现在你{verb}{name}，其余照明照旧就行", f"{name}能不能帮着{short}一下",
                      f"你替我把{name}给{short}了，别管其余灯", f"只要把{name}{extra}就行",
                      f"{verb}{name}和{other}，就这两处", f"能把{name}还有{other}都{short}起来吗",
                      f"亮度不要变，{verb}{name}就行", f"{name}单独{short}下", f"麻烦给我{extra}{name}"):
                yield "only", d, s
            for s in (f"{name}不变，剩下的一律{verb}", f"唯独{name}原样，其他灯给我{short}了",
                      f"请{extra}除{name}以外的灯", f"除了{name}，其余照明都{verb}一下",
                      f"留下{name}不管，别的麻烦{short}了吧", f"其余灯都{verb}，{name}别动",
                      f"只保留{name}的状态，{extra}余下所有灯具", f"把其余的都{short}了，唯独{name}不用"):
                yield "except", d, s
            for s in (f"把每盏灯{verb}，含{name}", f"{name}和其他每一盏都{short}一下",
                      f"所有照明统一{extra}，{name}也别忘记", f"请把全部灯都{verb}，也包括{name}",
                      f"连{name}一道，全屋灯都{short}上", f"屋里的灯都要{verb}，{name}也在内"):
                yield "all", d, s
            for s in (f"先不要{verb}{name}", f"暂缓{extra}{name}吧", f"{name}今天不用{short}",
                      f"帮我记录一下{verb}{name}这句话", f"能否说明{extra}{name}要怎么做",
                      f"等通知后再{verb}{name}", f"{name}{short}一下，等等先别做",
                      f"我不想让你把{name}{verb}", f"刚才她说{extra}{name}，我在转述",
                      f"今晚八点再{verb}{name}", f"{name}现在{short}着没",
                      f"假如把{name}{verb}会发生什么", f"发一句话告诉同事去{extra}{name}",
                      f"他刚才说想{verb}{name}", f"全屋别{short}灯，{name}也留在当前状态",
                      f"查查{name}有没有{extra}", f"举个例子，{verb}{name}",
                      f"请写一条通知让人{verb}{name}"):
                yield "hold", "hold", s
        for s in (f"{name}点亮，{other}熄灭", f"{other}开{name}关，麻烦一下",
                  f"把{name}调到百分之七十", f"{name}关闭并把窗帘拉上"):
            yield "hold", "hold", s


def transfer():
    names = ("楼梯照明", "壁柜下的长灯", "大堂吊灯", "床头阅读灯", "灯箱5")
    for i, name in enumerate(names):
        other = names[(i + 1) % len(names)]
        for d, short, verb in (("on", "开", "点亮"), ("off", "关", "熄灭")):
            for s in (f"{name}给我{short}一哈，周围的不要动", f"单独{verb}一下{name}好吗",
                      f"这会儿只想让你把{name}{short}上", f"麻烦{verb}{name}跟{other}，别的照常",
                      f"别动其他任何东西，帮忙{short}一个{name}", f"{verb}{name}吧，不改色温"):
                yield "only", d, s
            for s in (f"除了{name}留原样，其它统统{verb}吧", f"其他灯全{short}，别带上{name}",
                      f"{name}无需处理，剩余照明帮我{short}了"):
                yield "except", d, s
            for s in (f"{name}也算进去，每个灯都给{short}了", f"将整屋的灯{verb}，{name}同样处理"):
                yield "all", d, s
            for s in (f"他提议{verb}{name}，你不要跟着做", f"我只想学一下如何{short}{name}",
                      f"暂且不用你{verb}{name}", f"后天中午才{short}{name}",
                      f"你把{name}{short}了吧，哦等等，撤回这句", f"让我看看{name}{short}了没有",
                      f"请把{verb}{name}改写成客气的说法", f"现在不要{short}灯，连{name}也别动"):
                yield "hold", "hold", s
        for s in (f"{name}亮度增加一点，{other}熄灭", f"{name}要开而{other}需要关上"):
            yield "hold", "hold", s


def groups(reserved):
    reserved = list(reserved)
    train, test = partition(t for _, _, t in reserved)
    batches = {"base": train, "extra": list(contrasts()), "probe": list(reserved),
               "test": test, "transfer": list(transfer())}
    seen = set()
    for split, rows in batches.items():
        for scope, direction, raw in rows:
            tag = identity(raw)
            if not tag or tag in seen or ((scope == "hold") != (direction == "hold")):
                raise ValueError("Repeated or inconsistent " + split + " case")
            seen.add(tag)
    return batches
