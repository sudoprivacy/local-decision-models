"""Create synthetic paired Kelvin-role training rows and disjoint transfer cases."""

import hashlib
import json
import random
from pathlib import Path
from kelvin_operators import amounts, questions

TRAIN = [
    ("{lamp}请设成{v}。", ["set"]), ("最终给{lamp}用{v}。", ["set"]),
    ("把{lamp}色温降低到{v}。", ["lower_to"]), ("请把{lamp}下调至{v}。", ["lower_to"]),
    ("把{lamp}色温升高到{v}。", ["raise_to"]), ("请把{lamp}上调至{v}。", ["raise_to"]),
    ("把{lamp}色温降低{v}。", ["subtract"]), ("请给{lamp}减去{v}。", ["subtract"]),
    ("把{lamp}色温升高{v}。", ["add"]), ("请给{lamp}增加{v}。", ["add"]),
    ("{lamp}现在是{v}吗？", ["defer"]), ("晚一点再把{lamp}改到{v}。", ["defer"]),
    ("先别把{lamp}调成{v}。", ["defer"]), ("把“{lamp}设为{v}”写进说明。", ["defer"]),
    ("把色温是{v}的{lamp}关掉。", ["defer"]), ("在{lamp}原来的{old}基础上减少{v}。", ["context", "subtract"]),
    ("在{lamp}原来的{old}基础上增加{v}。", ["context", "add"]),
    ("{lamp}以前是{old}，改成{v}。", ["context", "set"]),
    ("把{lamp}改成{v}，原先用的{old}不用了。", ["set", "context"]),
    ("给{lamp}定在{old}还是{v}暂时未决定。", ["defer", "defer"]),
]
TRANSFER = [
    ("让{lamp}停在{v}。", ["set"]), ("用{v}作为{lamp}最后的读数。", ["set"]),
    ("{lamp}往暖处走，终点{v}。", ["lower_to"]), ("把{lamp}往冷处提到{v}。", ["raise_to"]),
    ("{lamp}再往下减{v}。", ["subtract"]), ("{lamp}比原值少{v}。", ["subtract"]),
    ("给{lamp}的原读数添上{v}。", ["add"]), ("{lamp}加的幅度是{v}。", ["add"]),
    ("{lamp}刚才{old}，我现在只要{v}。", ["context", "set"]),
    ("请让{lamp}比{old}低{v}。", ["context", "subtract"]),
    ("帮我解释怎样把{lamp}设到{v}。", ["defer"]), ("保留{lamp}，别变成{v}。", ["defer"]),
]
TRAIN_FIXTURES = [
    ("茶桌灯","3400K","三千四百开尔文","4600 K"), ("画框灯","2950K","两千九百五十开尔文","四千六百开尔文"),
    ("琴谱灯","300K","三百开尔文","5300 K"), ("窗台灯","5250K","五千二百五十开尔文","三千六百开尔文"),
]
HELD_FIXTURES = [
    ("琴房壁灯","3050K","三千零五十开尔文","四千九百开尔文"),
    ("搁板灯","250K","两百五十开尔文","4100 K"),
]


def examples(forms, fixtures):
    for name, digits, words, old in fixtures:
        for value in (digits, words):
            for template, labels in forms:
                text = template.format(lamp=name, v=value, old=old)
                yield [text, name, labels]


def prepare(root):
    rng = random.Random(149)
    training = list(examples(TRAIN, TRAIN_FIXTURES))
    transfer = list(examples(TRANSFER, HELD_FIXTURES))
    held = set(json.loads((root / "held-texts.json").read_text("utf8"))) | {r[0] for r in transfer}
    raw = {r[0] for r in training}
    if len(raw) != len(training) or raw & held:
        raise ValueError("Repeated or held-out employee wording in training")
    rows = []
    for text, name, labels in training:
        for (state, q, opts), label in zip(questions(text, name, amounts(text)), labels, strict=True):
            keys = list(opts)
            rng.shuffle(keys)
            rows.append(dict(state=json.dumps(state, ensure_ascii=False), questions=[
                dict(kind="choice", question=q, options=[opts[k] for k in keys], gold=keys.index(label))]))
    rng.shuffle(rows)
    data = root / "data"
    data.mkdir(exist_ok=True)
    file = data / "train.jsonl"
    file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf8")
    for name in ("validation", "test"):
        (data / (name + ".jsonl")).write_bytes(b"")
    (root / "transfer.json").write_text(json.dumps(transfer, ensure_ascii=False), "utf8")
    design = dict(steps=64, requests=len(raw), rows=len(rows), transfer=len(transfer), no_overlap=True,
                  train_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (root / "design.json").write_text(json.dumps(design), "utf8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
