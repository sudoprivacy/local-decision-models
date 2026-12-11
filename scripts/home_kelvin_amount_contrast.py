"""Prepare a synthetic contrast for absolute Kelvin values, changes and mentions."""
import hashlib
import json
import random
import unicodedata
from pathlib import Path


from home_room_kelvin import amount_question


TRAIN = {
    "endpoint": (
        "{a}调到{k}", "把{a}的色温加到{k}", "把{a}往下调，终点是{k}",
        "{a}开灯，温度最终停在{k}", "给{a}设个{k}的灯色", "{a}的色温改成{k}",
        "把{a}升高到{k}", "{a}帮忙调低至{k}", "想让{a}亮着，用{k}的色温",
        "{a}冷一点，表上调完应是{k}", "{a}换为{k}再保持", "点亮{a}，增加到{k}就好"),
    "difference": (
        "{a}调高{k}", "把{a}的色温再加{k}", "把{a}往下调，幅度是{k}",
        "{a}开灯，温度在原数上减{k}", "给{a}的色温加上{k}", "{a}的色温增量设成{k}",
        "把{a}再升高{k}", "{a}帮忙下调{k}", "让{a}亮着，比现在低{k}",
        "{a}冷一点，表上应比原先多{k}", "{a}按{k}的差额往下调", "点亮{a}，增加{k}就好"),
    "other": (
        "{a}现在是不是{k}", "把“{a}调到{k}”这句话转述给我", "先别把{a}的色温调到{k}",
        "明天再把{a}开成{k}", "{a}用{k}时怎么操作", "保持{a}现有的{k}，只打开电源",
        "不要把{a}的色温再加{k}", "举一个让{a}降到{k}的例子", "{a}曾经用{k}，这次只调亮度",
        "有人提议{a}调低{k}，先不做", "{a}的{k}只是参考读数", "我还没定是否把{a}设为{k}"),
}
HOLDOUT = {
    "endpoint": ("把{a}拨到{k}那一档", "{a}光色往上提，最后需要显示{k}",
                 "让{a}开着，想要的读数就写{k}", "把{a}的光色拉低直至{k}",
                 "{a}亮起来之后以{k}为准", "{a}改个色，落点{k}"),
    "difference": ("{a}基于眼下的读数多出{k}", "给{a}通电，色温往上挪{k}的距离",
                   "{a}不要设终点，每次往低处移{k}", "把{a}原来的温度扣掉{k}",
                   "点上{a}后让读数和原先相差{k}，往高处走", "{a}在现值上再追加{k}"),
    "other": ("{a}是不是曾经设置过{k}", "告诉我‘{a}调成{k}’这句话用日语怎样说",
              "等我通知再给{a}用{k}", "解释一下{a}为什么能调到{k}",
              "{a}本来就是{k}，只需送电", "撤回刚才让{a}改变{k}的意见"),
}


def examples(patterns, fixtures):
    for name, literal, before in fixtures:
        for label, forms in patterns.items():
            for form in forms:
                yield form.format(a=name, k=literal), literal, before, label


def normalized(raw):
    return "".join(unicodedata.normalize("NFKC", raw).split()).casefold()


def prepare(root):
    rng = random.Random(121145)
    names = ("玄廊灯", "织布灯", "小展柜灯", "西厢灯", "雨廊灯", "画桌灯", "玻璃案灯")
    literals = ("3200K", "4100开尔文", "3000 K", "4650K", "２９００Ｋ", "5200K", "3600开尔文")
    fixtures = zip(names, literals, (3900, 3600, 3000, 5500, 3500, 4300, 3700), strict=True)
    held = list(examples(HOLDOUT, (("观景灯", "3820 K", 4200), ("化妆镜灯", "4700开尔文", 3600))))
    extra = json.loads((root / "known.json").read_bytes())
    excluded = {normalized(raw) for raw in json.loads((root / "held-texts.json").read_bytes())}
    excluded.update(normalized(row[0]) for row in [*held, *extra])
    seen, train = set(), []
    for raw, literal, before, label in examples(TRAIN, fixtures):
        norm = normalized(raw)
        if norm in seen or norm in excluded:
            raise ValueError("Training wording overlap")
        seen.add(norm)
        state, question, opts = amount_question(raw, literal, before)
        keys = list(opts)
        rng.shuffle(keys)
        train.append({"state": json.dumps(state, ensure_ascii=False), "questions": [
            {"kind": "choice", "question": question, "options": [opts[k] for k in keys], "gold": keys.index(label)}]})
    replay = {}
    for line in (root / "parent-train.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        state = json.loads(row["state"])
        raw = state.get("员工原话") or state.get("用户原话")
        if raw and normalized(raw) not in seen | excluded:
            replay.setdefault(normalized(raw), row)
    train.extend(rng.sample(list(replay.values()), 68))
    rng.shuffle(train)
    assert len(train) == 320 and len(seen) == 252 and len(held) == 36
    data = root / "data"
    data.mkdir(exist_ok=True)
    train_file = data / "train.jsonl"
    train_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train), encoding="utf8")
    for split in ("validation", "test"):
        (data / (split + ".jsonl")).write_bytes(b"")
    (root / "transfer.json").write_text(json.dumps(held), encoding="utf8")
    (root / "design.json").write_text(json.dumps({"steps": 80, "classes": 3, "scope_rows": len(seen),
        "rehearsal": 68, "transfer": len(held), "known": len(extra), "no_overlap": True,
        "train_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest()}), encoding="utf8")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent)
