"""Offline synthetic lamp supervision. No device transport or online routing."""

import hashlib
import json
import random

from family_context import with_family_context
from joint_lamp_decision import ballot, supervised
from prepare_paired_lamp_turns import canonical


def order_examples(*, held):
    """Keep the meaning fixed over permutations and pair opposite directions."""
    layouts = (
        (("石阶灯", "陶罐灯", "海报灯"), ("前台灯", "宝瓶灯", "雨棚灯"),
         ("画台灯", "地毯灯", "茶水灯"))
        if held else
        (("檐廊灯", "石屏灯", "井台灯"), ("隔板灯", "轴画灯", "陈列灯"),
         ("格栅灯", "书台灯", "沙盘灯"), ("渡桥灯", "钟楼灯", "边桌灯"))
    )
    rng = random.Random(9252 if held else 9251)
    for i, (family, x, y) in enumerate(layouts):
        first, second = family + "1", family + "2"
        inventory = [x, first, y, second]
        if held and i == 2:
            inventory.append(family + "3")
        a, b = inventory[i], inventory[(i + 1) % 4]
        siblings = [n for n in inventory if n not in (x, y)]
        seed = rng.getstate()
        for verb, reverse, mark, inverse in (("打开", "关掉", "+", "-"), ("关掉", "打开", "-", "+")):
            rng.setstate(seed)
            everyone = dict.fromkeys(inventory, mark)
            without = {n: mark for n in inventory if n != a}
            family_only = dict.fromkeys(siblings, mark)
            just = {a: mark}
            both = {a: mark, b: mark}
            different = {a: mark, b: inverse}
            tasks = [
                (f"请{verb}房间照明，唯独{a}照旧", without, 0),
                (f"别碰{a}，麻烦{verb}除此之外的各盏灯", without, 0),
                (f"就{a}不用管，别的都{verb}", without, 0),
                (f"能把这一屋子每个灯都{verb}吗", everyone, 0),
                (f"只要{family}这个系列统统{verb}", family_only, 0),
                (f"{b}留着别动，单独{verb}{a}", just, 0),
                (f"请同时{verb}{b}、{a}", both, 0),
                (f"{a}需要{verb}，而{b}需要{reverse}", different, 0),
                (f"都说了不用{verb}所有的{family}", None, 2),
                (f"不许把屋里所有照明都{verb}", None, 2),
                (f"如何一边{verb}{a}一边{reverse}{b}呢", None, 2),
                (f"请在晚餐后{verb}{a}以外的灯", None, 1),
                (f"想让{a}更亮，再{verb}{b}", None, 3),
                (f"把{family}全部{verb}，还有纱帘拉上", None, 3),
            ] if held else [
                (f"{a}不要跟着变，屋里剩余的灯都{verb}", without, 0),
                (f"麻烦{verb}整屋的灯，但{a}得保持不变", without, 0),
                (f"除{a}以外的照明全要{verb}", without, 0),
                (f"保留{a}，把其他灯全{verb}", without, 0),
                (f"所有灯具都给我{verb}，包括{a}", everyone, 0),
                (f"把所有{family}都给我{verb}", family_only, 0),
                (f"{family}整个系列一起{verb}，其余照旧", family_only, 0),
                (f"{a}单独{verb}，{b}保持现状", just, 0),
                (f"{b}不动，就把{a}{verb}", just, 0),
                (f"请一起{verb}{a}和{b}", both, 0),
                (f"{verb}{a}，同时把{b}{reverse}", different, 0),
                (f"{b}{reverse}，{a}则{verb}", different, 0),
                (f"{family}不要全部{verb}，先维持原样", None, 2),
                (f"{('屋里', '这里', '这间房', '房间里')[i]}全部灯都别{verb}了，暂时不动", None, 2),
                (f"把{a}和{b}都{verb}该怎么操作", None, 2),
                (f"帮我改写这句话，把{family}都{verb}", None, 2),
                (f"等到明早才{verb}{a}以外的灯", None, 1),
                (f"以后我说出门就{verb}{family}", None, 1),
                (f"把{b}亮度设到七成，{verb}{a}", None, 3),
                (f"{verb}{family}，还要把帘子收起", None, 3),
            ]
            for index, (text, goals, scope) in enumerate(tasks):
                order = rng.sample(inventory, len(inventory))
                # Both training views use the same punctuation. The test harness
                # reverses each held-out room independently during inference.
                for names in ([order] if held else [order, order[::-1]]):
                    yield dict(text=text + ("。" if (index + i) % 2 else ""), names=names,
                               scope=scope, want="".join(goals.get(n, ".") for n in names) if goals else None)


def training_item(row):
    text, names = row["text"], row["names"]
    if row["scope"] == 0:
        item = supervised(text, names, 0, row["want"])
    else:
        if row["want"] is not None or row["scope"] not in (1, 2, 3):
            raise ValueError("An incomplete or deferred request cannot authorize a partial plan")
        # In addition to teaching scope, teach every device head to abstain
        # when immediate power alone cannot express the entire request.
        item = ballot(text, names)
        item["questions"][0]["gold"] = row["scope"]
        for q in item["questions"][1:]:
            q["gold"] = 0
    return with_family_context(item, names, "state")


def freeze(root, extra=()):
    train, held = (list(order_examples(held=value)) for value in (False, True))
    unseen = held + list(extra)
    if {canonical(r["text"]) for r in train} & {canonical(r["text"]) for r in unseen}:
        raise ValueError("Evaluation text overlaps training")
    if {name for r in train for name in r["names"]} & {name for r in unseen for name in r["names"]}:
        raise ValueError("Evaluation lamps overlap training")
    rows = [training_item(r) for r in train]
    random.Random(5129).shuffle(rows)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    check = json.dumps(held, ensure_ascii=False).encode()
    spec = {"steps": len(rows) // 4, "examples": len(rows), "held_count": len(held),
            "no_overlap": True, "train": hashlib.sha256(data).hexdigest(),
            "held": hashlib.sha256(check).hexdigest()}
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, content in [("train.jsonl", data), ("held.private.json", check),
                          ("design.json", json.dumps(spec).encode())]:
        with (root / name).open("xb") as f:
            f.write(content)
    return spec
