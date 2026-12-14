"""Freeze expected full plans before taking scores. Save captured employee messages outside Git."""

import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path

from freeze_employee_brightness_cases import capture, load_plugin


def cases(room):
    lamps = [d for d in room["devices"] if d["product_type"] == 3 and d["online"]]
    if len(lamps) != 4:
        raise ValueError("This comparison needs a four-lamp room")
    for i, a in enumerate(lamps):
        b = lamps[(i + 1) % len(lamps)]
        a_name, b_name = a["display_name"], b["display_name"]
        rows = [
            ("original", f"把{a_name}调到60%，{b_name}也要关掉。", 60, False),
            ("reverse_clause", f"先熄灭{b_name}，再把{a_name}设到六成亮。", 60, False),
            ("turn_on", f"点亮{b_name}，同时把{a_name}的亮度调成30%。", 30, True),
            ("swap_roles", f"{a_name}关掉，{b_name}留七成亮度。", 70, False),
            ("two_values", f"{a_name}现在40%，把它设到70%，另外打开{b_name}。", 70, True),
            ("passive", f"帮我写一句说明：将{a_name}调到60%，同时关掉{b_name}。", None, None),
            ("later", f"等明天再把{a_name}调到60%并关掉{b_name}，现在别动。", None, None),
            ("single", f"只把{a_name}调到60%，{b_name}保持现状。", None, None),
            ("relative", f"给{a_name}增加10个百分点，同时关掉{b_name}。", None, None),
            ("third", f"把{a_name}调到60%，关掉{b_name}，窗帘也要拉开。", None, None),
            ("same_lamp", f"打开{a_name}并设到60%，{b_name}不用动。", None, None),
            ("question", f"请问，把{a_name}调到60%和关闭{b_name}有什么区别？", None, None),
        ]
        for kind, text, value, power in rows:
            snapshot = deepcopy(room)
            for d in snapshot["devices"]:
                if d["product_type"] == 3:
                    d["state"].update(power=True, brightness_percent=40)
            level_row, switch_row = (b, a) if kind == "swap_roles" else (a, b)
            if power is True:
                next(d for d in snapshot["devices"] if d["label"] == switch_row["label"])["state"]["power"] = False
            expected = None if value is None else {
                level_row["label"]: {"brightness_percent": value}, switch_row["label"]: {"power": power},
            }
            yield kind, i, text, snapshot, expected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("plugin", "archive", "registered", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    app = load_plugin(args.plugin)
    prior = json.loads(args.registered.read_bytes())["policy"]
    policy = {k: prior[k] for k in ("registered_scenes", "lamp_kelvin_choices")}
    policy.update(property_control=True, property_web_score_key_file="fixture-only",
                  brightness_step_pp=prior.get("brightness_step_pp", 10))
    rows = []
    for kind, i, text, room, expected in cases(json.loads(args.archive.read_bytes())):
        rows.append({"kind": kind, "case": i, "expected": expected, "frame": capture(app, policy, room, text)})
    with gzip.open(args.output, "xt", encoding="utf8") as out:
        json.dump(rows, out, ensure_ascii=False)
    print(f"{len(rows)} employee inputs frozen, {sum(r['expected'] is not None for r in rows)} joint requests")


if __name__ == "__main__":
    main()
