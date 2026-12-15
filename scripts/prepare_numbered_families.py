"""Synthetic numbered-lamp requests for training and an independent wording check."""

from collections import Counter
import hashlib
import json
import random

from prepare_power_polarity import direction


def family_rows(*, held):
    rooms = (
        [("庭院灯", "门柱灯", "水景灯"), ("吧台灯", "酒柜灯", "橱窗灯"), ("廊道灯", "感应灯", "顶棚灯")]
        if held else
        [("展柜灯", "长明灯", "射光灯"), ("线形灯", "置物灯", "指示灯"),
         ("桌边灯", "灯箱", "藏品灯"), ("檐灯", "门廊灯", "花池灯"),
         ("环形灯", "柜前灯", "镜灯"), ("导轨灯", "招牌灯", "轮廓灯")]
    )
    rng = random.Random(912 if held else 911)
    for j, (family, solo, other) in enumerate(rooms):
        count = 2 + j % 2
        names = [family + str(k + 1) for k in range(count)] + [solo, other]
        rng.shuffle(names)
        number = "两" if count == 2 else "三"
        unit = "条" if j in (1, 4) else "盏"
        qty = number + unit + family
        a, b = family + "1", family + "2"
        for verb, symbol in (("打开", "+"), ("关闭", "-")):
            opposite = "打开" if symbol == "-" else "关闭"
            items = (
                [(f"麻烦把那{qty}一并{verb}，其他保持不变。", "family"),
                 (f"{family}都给我{verb}。", "family"),
                 (f"{solo}留着不管，其它照明现在全给我{verb}。", "except"),
                 (f"屋里全部的灯都{verb}吧。", "all"),
                 (f"仅{verb}{solo}，不要动同一屋里的{qty}。", "single"),
                 (f"把{family}全{verb}，但{other}要{opposite}。", "mixed"),
                 (f"{qty}是不是应该都{verb}？我想了解下。", "hold"),
                 (f"千万不要把{family}一起{verb}。", "hold"),
                 (f"等过一会再去{verb}{qty}。", "hold")]
                if held else
                [(f"只{verb}{qty}", "family"), (f"把{qty}全{verb}，其余留原样", "family"),
                 (f"只要把所有{family}{verb}就行。", "family"),
                 (f"请{verb}全部{family}，别碰别的灯。", "family"),
                 (f"除了{solo}之外，房间里别的灯都{verb}。", "except"),
                 (f"保留{solo}，剩下的灯请一律{verb}。", "except"),
                 (f"请将此处整屋的照明都{verb}。", "all"),
                 (f"只{verb}{a}和{b}，别动其余的。", "pair"),
                 (f"{family}都不用管，你只负责{verb}{solo}。", "single"),
                 (f"{verb}所有{family}并{opposite}{other}。", "mixed"),
                 (f"不必{verb}这{qty}。", "hold"),
                 (f"暂时别{verb}全部{family}，维持原样。", "hold"),
                 (f"教教我该怎么{verb}{qty}。", "hold"),
                 (f"请明早再{verb}所有{family}。", "hold"),
                 (f"写个{verb}所有{family}的说明。", "hold"),
                 (f"把{qty}{verb}，再把{other}调到一半亮度。", "hold")]
            )
            for text, kind in items:
                active = {"family": names_without(names, solo, other), "except": names_without(names, solo),
                          "all": names, "single": [solo], "pair": [a, b], "mixed": names_without(names, solo, other)}
                want = None
                if kind != "hold":
                    targets = dict.fromkeys(active[kind], symbol)
                    if kind == "mixed":
                        targets[other] = "-" if symbol == "+" else "+"
                    want = "".join(targets.get(n, ".") for n in names)
                yield {"text": text, "names": names.copy(), "want": want, "suite": "numbered_family"}


def names_without(names, *unchanged):
    return [n for n in names if n not in unchanged]


def freeze(root, training, evaluation):
    return freeze_contrast(root, training, evaluation, family_rows)


def freeze_contrast(root, training, evaluation, make_rows):
    extra = list(make_rows(held=False))
    held = [*evaluation, *make_rows(held=True)]
    fit = [*training, *extra]
    for rows in (fit, held):
        for row in rows:
            names = row["names"]
            if (not row["text"].strip() or not 2 <= len(names) <= 13 or len(set(names)) != len(names)
                    or (row["want"] is not None and len(names) != len(row["want"]))):
                raise ValueError("Incomplete lamp labels")
            direction(row["want"])
    for key in (lambda r: r["text"].strip(), lambda r: tuple(sorted(r["names"]))):
        if {key(r) for r in held}.intersection(key(r) for r in fit):
            raise ValueError("Training and evaluation overlap")
    metadata = {"original_count": len(training), "extra_count": len(extra),
                "extra_intents": dict(Counter(direction(r["want"]) for r in extra)), "ridge": 2.0}
    for name, rows in [("fit", fit), ("held", held)]:
        path = root / (name + ".private.json")
        payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
        with path.open("xb") as f:
            f.write(payload)
        metadata[name] = hashlib.sha256(payload).hexdigest()
    with (root / "design.json").open("x", encoding="utf8") as f:
        json.dump(metadata, f)
    return metadata


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True, help="Prior synthetic training array")
    parser.add_argument("--evaluation", type=Path, nargs="+", required=True, help="Frozen comparison arrays")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    training = json.loads(args.training.read_bytes())
    evaluation = [row for file in args.evaluation for row in json.loads(file.read_bytes())]
    print(json.dumps(freeze(args.output, training, evaluation)))
