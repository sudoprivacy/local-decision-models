"""Compare concrete before/after choices on frozen synthetic Kelvin requests."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

from home_target_score import load_engine, score_options


def effect_question(raw, literal, before):
    match = re.fullmatch(r"\s*([0-9]+)\s*(?:K|开尔文)\s*", unicodedata.normalize("NFKC", literal), re.I)
    if not match:
        raise ValueError("Expected one integer Kelvin literal in this experiment")
    value = int(match[1])
    return {"员工原话": raw, "色温起点": f"{before} K"}, "只理解这句话。哪一项准确描述了这次要求的色温变化？", {
        "endpoint": f"从 {before} K 直接调到 {value} K，调完读数为 {value} K。",
        "difference": f"从 {before} K 再改变 {value} K，往高是 {before + value} K，往低是 {before - value} K。",
        "other": "现在没有要求唯一的新色温，保持原状或先问清楚。",
    }


def transfer_pairs():
    templates = {
        "endpoint": ("请让{n}亮着，把读数提到{k}。", "{n}的定值取{k}，从当前读数调过去。", "开着{n}，降至{k}就停。", "{n}跟现在差多少不用管，最终{k}。"),
        "difference": ("请让{n}亮起来并上调{k}。", "点亮{n}，再在这个读数之上叠加{k}。", "{n}少掉{k}就行，它原来是多少我不清楚。", "{n}往下走{k}，别弄成最终读数。"),
        "other": ("如果把{n}往上提{k}会怎样？", "把『{n}改到{k}』抄给我，灯先照旧。", "{n}刚才是{k}吧？", "一会儿准备调{n}到{k}，先别执行。"),
    }
    return [(form.format(n=name, k=literal), literal, before, label)
            for name, literal, before in (("绣架灯", "3150K", 4100), ("琴旁灯", "4850开尔文", 3650))
            for label, forms in templates.items() for form in forms]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("--root", type=Path, default=Path("/job"))
    parser.add_argument("--model", type=Path, default=Path("/work/model"))
    parser.add_argument("--adapter", type=Path, default=Path("/fixture/adapter"))
    args = parser.parse_args()
    from home_room_kelvin import amount_question
    from home_kelvin_amount_contrast import normalized

    previous = [(name, json.loads((args.root / (name + ".json")).read_bytes()))
                for name in ("known", "transfer")]
    new = transfer_pairs()
    excluded = {normalized(row[0]) for _, rows in previous for row in rows}
    excluded.update(normalized(raw) for raw in json.loads((args.root / "held-texts.json").read_bytes()))
    for line in (args.root / "train.jsonl").read_bytes().splitlines():
        state = json.loads(json.loads(line)["state"])
        excluded.update(normalized(state[k]) for k in ("员工原话", "用户原话") if isinstance(state.get(k), str))
    new_text = {normalized(row[0]) for row in new}
    if new_text & excluded or len(new_text) != len(new):
        raise ValueError("New transfer split overlaps an existing split or itself")
    engine = load_engine(args.model, args.adapter)
    with (args.root / (args.stage + ".jsonl")).open("x", encoding="utf-8") as out:
        for group, rows in [*previous, ("new", new)]:
            for i, (raw, literal, before, label) in enumerate(rows):
                for variant, formulate in (("concrete", effect_question), ("original", amount_question)):
                    if variant == "original" and group != "new":
                        continue  # Already scored with both orders in the parent comparison.
                    state, question, options = formulate(raw, literal, before)
                    for reverse in (False, True):
                        keys = list(reversed(options)) if reverse else list(options)
                        score = score_options(engine, state, dict(question=question, options=[options[k] for k in keys]))
                        p = score["probabilities"]
                        if len(p) != len(keys):
                            raise ValueError("Option scores do not match the frame")
                        choice = keys[p.index(max(p))] if p.count(max(p)) == 1 else "tie"
                        out.write(json.dumps(dict(group=group, i=i, variant=variant, reverse=reverse,
                                                  label=label, choice=choice, ms=score["latency_ms"])) + "\n")
                        out.flush()


if __name__ == "__main__":
    main()
