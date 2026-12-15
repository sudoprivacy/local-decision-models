"""Matched, synthetic family and numbered-member questions for the lamp adapter."""

import json
import random

from home_lamp_relation import reference_options, relation_questions


TRAIN_ROOMS = (
    ("踏步灯", "纸罩灯", "前台吊灯"),
    ("镜边灯", "橱窗灯", "线性吊灯"),
    ("廊灯", "展柜灯", "长桌灯"),
)
HELD_ROOMS = (("沙发灯", "屏风灯", "餐椅灯"), ("门廊灯", "装饰吊灯", "餐边灯"))
TRAIN_FRAMES = {
    "except": "{name}维持目前的状态，别处的灯统一{verb}。",
    "only": "仅把{name}{verb}，剩余照明都不变。",
}
HELD_FRAMES = {
    "except": "能不能把屋里除{name}之外的照明一律{verb}？",
    "only": "麻烦{verb}{name}就行，不用管别处。",
}


def comparisons(*, held=False):
    """Vary one reference at a time, keeping the two power verbs and both orders."""
    rooms, frames = (HELD_ROOMS, HELD_FRAMES) if held else (TRAIN_ROOMS, TRAIN_FRAMES)
    for family, left, right in rooms:
        first, second = family + "1", family + "2"
        lamps = (first, left, second, right)
        for described, reference in (
            (first, (first,)), (second, (second,)), (family, (first, second)),
            (second + "和" + left, (second, left)),
        ):
            for relation, frame in frames.items():
                for verb in ("打开", "关闭"):
                    raw = frame.format(name=described, verb=verb)
                    for order in (lamps, lamps[::-1]):
                        yield raw, order, relation, tuple(sorted(reference))


def training_rows(held_texts, held_names, *, seed=1216218):
    """Return model input rows only. Never use observations or held text as training data."""
    rng = random.Random(seed)
    withheld = list(comparisons(held=True))
    texts = set(held_texts).union(row[0] for row in withheld)
    reserved = set(held_names).union(name for _, names, *_ in withheld for name in names)
    rows = []
    for raw, names, relation, reference in comparisons():
        if raw in texts or not reserved.isdisjoint(names):
            raise ValueError("Matched lamp questions overlap the evaluation split")
        specs = relation_questions(raw, list(names), reference_options(names))
        for (state, question, choices), answer in zip(specs, (relation, reference), strict=True):
            keys = list(choices)
            rng.shuffle(keys)
            rows.append({"state": json.dumps(state, ensure_ascii=False), "questions": [{
                "kind": "choice", "question": question,
                "options": [choices[k] for k in keys], "gold": keys.index(answer),
            }]})
    rng.shuffle(rows)
    return rows
