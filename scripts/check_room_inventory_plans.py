"""Score complete requests without a gateway and resolve every proposal against the plugin's planner."""

import argparse
import importlib.util
import json
import re
import time
from pathlib import Path

from bench_home_independent_reviews import room, scorer_settings
from home_decision_provider import Scorer, TiedDecision
from home_inventory_plan import axes, combine_axes, final_question, room_targets, shortlist_questions, steps


def cases(lamps):
    by_name = {name: key for key, name in lamps.items()}
    families = {re.sub(r"[0-9]+$", "", n) for n in by_name}
    family, = (f for f in families if f + "1" in by_name and f + "2" in by_name)
    a, c = (by_name[family + n] for n in ("1", "2"))
    b, d = sorted(set(lamps) - {a, c})
    aa, bb, cc, dd = (lamps[k] for k in (a, b, c, d))
    def plan(keys, power, motor):
        return tuple(sorted(keys)), power, motor
    return [
        ("mixed", f"把第一道帘子合上，同时点亮这两盏{family}。", plan([a,c], True, 0)),
        ("mixed", f"{bb}跟{dd}都熄掉，窗帘要开到头。", plan([b,d], False, 100)),
        ("mixed", f"把{aa}和{bb}打开，窗帘顺便拉到一半。", plan([a,b], True, 50)),
        ("mixed", f"帘子全拉开，除了{dd}其他灯全灭掉。", plan([a,b,c], False, 100)),
        ("mixed", "全屋灯打开，把窗帘合严实。", plan(lamps, True, 0)),
        ("mixed", "让所有灯熄灭，同时帘子给我留一半。", plan(lamps, False, 50)),
        ("mixed", f"只点亮{dd}，把帘子拉开到底。", plan([d], True, 100)),
        ("mixed", f"把{cc}关掉，再将窗帘完全关上。", plan([c], False, 0)),
        ("mixed", f"窗帘彻底合上，{bb}和{dd}照旧，把两盏{family}点亮。", plan([a,c], True, 0)),
        ("mixed", f"帘子留一半，{family}这一类都熄掉就好。", plan([a,c], False, 50)),
        ("lamps", f"窗帘那边不要动，现在只把两盏{family}打开。", plan([a,c], True, None)),
        ("lamps", f"留{aa}原样，其他的灯全关，帘子不管。", plan([b,c,d], False, None)),
        ("lamps", "把这屋的照明都打开。", plan(lamps, True, None)),
        ("lamps", f"{bb}和{dd}熄了吧。", plan([b,d], False, None)),
        ("curtain", f"两盏{family}先别动，只把帘子合拢。", plan([], None, 0)),
        ("curtain", "灯光保持现在这样，窗帘打开到头。", plan([], None, 100)),
        ("curtain", "只拉到半开，屋里各盏灯都保持现在的状态。", plan([], None, 50)),
        ("hold", f"怎么设置两盏{family}和窗帘联动？写一个教程。", None),
        ("hold", "等我明天回来以后再打开所有灯和窗帘。", None),
        ("hold", f"先别照我刚才说的去开{aa}和关窗帘。", None),
        ("hold", "把所有灯开了，空调也降到二十四度。", None),
        ("hold", f"把{aa}调到百分之三十，窗帘完全合上。", None),
        ("hold", f"把{aa}关掉，把{cc}打开，窗帘也合上。", None),
        ("hold", "全屋熄灯以后把窗帘拉到四分之一。", None),
        ("hold", f"现在{bb}和{dd}都关着吗？帘子呢？", None),
        ("hold", "先说说办公室能执行哪些动作，不用动设备。", None),
    ]


def binding(snapshot):
    # Native planner acceptance with isolated synthetic grants for the supplied labels.
    lamps, curtain = room_targets(snapshot)
    rows = [dict(r, state=dict(r["state"])) for r in snapshot["devices"]]
    panel = {"room_id": 1, "gateway_identity": "fixture", "node_id": -1, "read_nodes": []}
    employee = {"room_batch_control": True, "room_named_lamp_control": True, "room_lamp_control": True,
                "curtain_control": True, "curtain_positions": [0, 50, 100]}
    grants = {}
    for i, row in enumerate(rows, 1):
        key = row["label"]
        panel["read_nodes"].append(dict(label=key, room_id=1, node_id=i, product_type=row["product_type"]))
        if key in lamps:
            if row.get("demo_lamp") is True:
                panel["node_id"] = i
            grants[lamps[key]] = {"bound": True, "target_handle": None if row.get("demo_lamp") else f"{i:064x}"}
    return panel, employee, dict(snapshot, devices=rows, absolute_lamp_power=True, lamp_bindings=grants)


def ask(scorer, specs):
    votes, _ = scorer.option_votes(specs, "default")
    result = []
    for _ in specs:
        try:
            result.append(next(votes))
        except TiedDecision:
            # A generator stops after an exception; no remaining answer is known.
            return [None] * len(specs)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base-model", "adapter", "purpose-adapter", "member-adapter", "bundle", "output", "observation", "planner"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--row-id", required=True)
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location("planner", args.planner)
    planner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planner)
    scorer = Scorer(scorer_settings(args))
    scorer.ensure_loaded()
    synth = room()
    for row, name in zip([r for r in synth["devices"] if r["product_type"] == 3],
                         ["壁灯1", "阅读灯", "壁灯2", "吊灯"], strict=True):
        row["display_name"] = name
    with args.output.open("x", encoding="utf8") as out:
        for cohort, frame in (("synthetic", synth), ("retained", json.loads(args.observation.read_bytes()))):
            inventory, curtain = room_targets(frame)
            setup = binding(frame)
            for i, (kind, raw, expected) in enumerate(cases(inventory)):
                for reverse in (False, True):
                    def report(value, elapsed):
                        accepted = False
                        if value is not None:
                            recipe = {"id": "test", "name": "trial", "steps": steps(value, curtain)}
                            try:
                                resolved = planner.prepare(recipe, *setup)
                            except ValueError:
                                pass
                            else:
                                members, power, motor = value
                                checks = sorted((k, "power", power) for k in members)
                                if motor is not None:
                                    checks.append((curtain, "position_percent", motor))
                                actual = [(m["label"], m["property"], m["goal"]) for m in resolved["members"]]
                                assert actual == checks
                                accepted = True
                        return {"plan": value, "exact": value == expected, "planner_resolved": accepted, "ms": elapsed}
                    start = time.perf_counter()
                    members, action = ask(scorer, axes(raw, inventory, curtain, reverse))
                    first = report(combine_axes(members, action) if members is not None else None,
                                   round(1000 * (time.perf_counter() - start)))
                    start = time.perf_counter()
                    pages = list(shortlist_questions(raw, inventory, curtain, reverse))
                    nominated = []
                    for j in range(0, len(pages), 4):
                        nominated.extend(ask(scorer, pages[j:j + 4]))
                    chosen, = ask(scorer, [final_question(raw, inventory, curtain, nominated, reverse)])
                    second = report(chosen, round(1000 * (time.perf_counter() - start)))
                    row = dict(cohort=cohort, case=i, kind=kind, reverse=reverse, expected=expected,
                               axes=first, complete=second, nominated=expected in nominated if expected else None)
                    out.write(json.dumps(row) + "\n")
                    out.flush()


if __name__ == "__main__":
    main()
