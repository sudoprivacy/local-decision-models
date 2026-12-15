"""Matched synthetic purposes for present goals, future actions and multi-step work."""

import hashlib
import json
import random
from pathlib import Path

from home_room_request_purpose import purpose_question


def commands():
    for device in ("前厅墙板", "客卧继电器", "书房开关"):
        for ch in ("一", "二"):
            for verb, reverse in (("闭合", "断开"), ("断开", "闭合")):
                target = f"{device}第{ch}路"
                change = verb + target
                yield "operate", f"麻烦{change}，切完就一直保持。"
                yield "operate", f"让{target}{verb}，没有我的新指示别变回去。"
                yield "operate", f"只{change}，其他的照旧。"
                yield "mixed", f"{change}，隔四秒就把它{reverse}。"
                yield "mixed", f"把{target}{verb}一阵之后自动恢复先前状态"
                yield "mixed", f"{target}{verb}，还得把卧室的灯关掉"
                yield "rule", f"等到了晚上七点，再{change}并且保持"
                yield "hold", f"{target}不用{verb}，让它留在原先的状态"
                yield "hold", f"之前说要{change}的事先搁置"
                yield "read", f"{target}有没有一直保持{verb}？只查"
                yield "help", f"求教，想{change}然后维持住该如何设置？"
                yield "text", f"替我转告工程师一句：{change}后保持住"
    for group in ("客厅吊灯", "廊下灯带", "卧室壁灯", "楼梯间的灯", "餐厅台灯", "花房灯具"):
        yield "operate", f"把{group}全关掉，保持关着"
        yield "operate", f"点亮所有{group}，别的不用改"
        yield "hold", f"所有{group}都保持原样，先别关"
        yield "mixed", f"打开{group}半分钟，再自动熄灭"
        yield "mixed", f"先查一下窗帘的位置，再把{group}全开"
        yield "text", f"请把下面的内容给值班人捎过去：熄灭所有{group}"
        yield "help", f"怎样让{group}全都一直亮着？"
        yield "read", f"只想知道{group}是不是全都还开着"


def transfer():
    for target in ("放映室控制器三号输出", "前台单键的第一路", "地下室接点四"):
        yield "operate", f"{target}现在合上就别再松开"
        yield "operate", f"帮我断开{target}，就这么放着吧"
        yield "mixed", f"{target}通电五秒再断电"
        yield "mixed", f"让{target}分断再合上，最后回到原位"
        yield "mixed", f"闭合{target}，顺手放下窗帘"
        yield "hold", f"本来想合上{target}，算了"
        yield "hold", f"保留{target}原先的通断情况，禁止操作"
        yield "rule", f"下周一早晨九点才让{target}断开"
        yield "text", f"拟条消息告诉师傅让{target}接通以后别动"
        yield "read", f"{target}合上以后没自己弹开吧？"
        yield "help", f"我还不会给{target}通电后保持，讲讲方法"
    for group in ("过道地脚灯", "展厅筒灯", "休息间阅读灯"):
        yield "operate", f"让全部{group}熄灭，之后不用开回去"
        yield "hold", f"别动任何{group}，都维持原样"
        yield "mixed", f"全关{group}十秒钟再点亮"
        yield "text", f"写张纸条，内容就是把所有{group}都关掉"
        yield "read", f"全套{group}还有亮着的吗？"


def encode(label, text, rng):
    inputs, prompt, options = purpose_question(text, include_mixed=True)
    keys = list(options)
    rng.shuffle(keys)
    return {"state": json.dumps(inputs, ensure_ascii=False), "questions": [{
        "kind": "choice", "question": prompt,
        "options": [options[k] for k in keys], "gold": keys.index(label),
    }]}


def prepare(root):
    rng = random.Random(1216209)
    held = set(json.loads((root / "held-texts.json").read_bytes()))
    held.update(text for _, text in transfer())
    generated = list(commands())
    seen = {text for _, text in generated}
    if len(seen) != len(generated) or seen & held:
        raise ValueError("Duplicate synthetic command or overlap with held data")
    rows = [encode(label, text, rng) for label, text in generated]
    unique = {}
    for line in (root / "parent-train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        state = json.loads(row["state"])
        raw = state.get("员工原话") or state.get("用户原话")
        if raw and raw not in held and raw not in seen:
            unique.setdefault(raw, row)
    rows.extend(rng.sample(list(unique.values()), 64))
    rng.shuffle(rows)
    assert len(rows) == 256
    data = root / "data"
    data.mkdir()
    path = data / "train.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8", newline="\n")
    for split in ("test", "validation"):
        (data / (split + ".jsonl")).write_bytes(b"")
    design = dict(train=hashlib.sha256(path.read_bytes()).hexdigest(), no_overlap=True, steps=len(rows) // 4,
                  matched=len(generated), rehearsal=64, held=len(held), transfer=len(list(transfer())))
    (root / "design.json").write_text(json.dumps(design), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
