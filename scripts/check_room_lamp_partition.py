"""Compare the full room scorer on prior fixtures and a private retained observation."""

import argparse
import importlib.util
import json
import time
from pathlib import Path

from bench_home_independent_reviews import room, scorer_settings
from check_home_lamp_set import fresh_cases
from check_lamp_partition_review import cases
from home_decision_provider import Scorer


def challenge_cases():
    a, b, c, d = (f"色温灯{i}" for i in range(1, 5))
    return [
        ("窗帘那边原样；只把阅读灯跟吊灯都熄掉。", "turn_off", [b, d]),
        ("全屋照明全开，帘子位置不用动。", "turn_on", [a, b, c, d]),
        ("把两盏壁灯点亮就行，阅读灯和吊灯都不用碰。", "turn_on", [a, c]),
        ("只关掉壁灯1和吊灯，窗帘不需要动。", "turn_off", [a, d]),
        ("把这里的灯全熄掉，并把窗帘收到一半。", None, []),
        ("把壁灯全部打开，继电器那一路也请接通。", None, []),
        ("先全屋灯开，再把窗帘收到一半。", None, []),
        ("打开两边的壁灯，并让阅读灯降到30%的亮度。", None, []),
        ("壁灯全开还是全关还没定，等我确认。", None, []),
        ("你给我写个演示句：把灯全关、窗帘合上。", None, []),
        ("阅读灯开，另一盏吊灯要做相反的动作。", None, []),
        ("如果下雨，到时再打开两盏壁灯。", None, []),
    ]


def groups_for_check(args):
    first = room()
    yield "original", first, cases(), (False, True)
    alternate = room()
    rows = [r for r in alternate["devices"] if r["product_type"] == 3]
    for r, name in zip(rows, ("壁灯1", "阅读灯", "壁灯2", "吊灯"), strict=True):
        r["display_name"] = name
        r.pop("demo_lamp", None)
    yield "fresh", alternate, fresh_cases(), (False, True)
    if args.compare_scope:
        yield "challenge", alternate, challenge_cases(), (False, True)
    if args.observation:
        frame = json.loads(args.observation.read_bytes())
        expected_names = ("灯带1", "筒灯", "灯带2", "射灯")
        ids = {r["display_name"]: r["label"] for r in frame["devices"] if r["product_type"] == 3}
        if set(ids) != set(expected_names) or len(frame["devices"]) != 13:
            raise ValueError("office fixture changed; require a new expected inventory")
        fixture_labels = [r["label"] for r in first["devices"] if r["product_type"] == 3]
        remap = dict(zip(fixture_labels, (ids[name] for name in expected_names), strict=True))
        suite = [(text, act, [remap[label] for label in selected]) for text, act, selected in cases()]
        yield "retained", frame, suite, (False,)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-model", "adapter", "purpose-adapter", "member-adapter", "bundle", "output", "consumer"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--observation", type=Path)
    parser.add_argument("--compare-scope", action="store_true")
    parser.add_argument("--row-id", required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("field_group_consumer", args.consumer)
    consumer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(consumer)
    settings = scorer_settings(args)
    settings.batch_independent_reviews = True
    scorer = Scorer(settings)
    scorer.ensure_loaded()
    with args.output.open("x", encoding="utf8") as out:
        for family, frame, suite, orders in groups_for_check(args):
            for reverse in orders:
                snap = dict(frame, devices=list(reversed(frame["devices"])) if reverse else frame["devices"])
                lamps = {r["label"] for r in snap["devices"] if r["product_type"] == 3}
                for i, (raw, action, labels) in enumerate(suite):
                    data = {"family": family, "case": i, "reverse": reverse, "expected": [action, sorted(labels)]}
                    modes = ["base", "review", "scope"] if args.compare_scope else ["base", "review"]
                    rotate = i % len(modes)
                    for mode in modes[rotate:] + modes[:rotate]:
                        settings.review_lamp_partition = mode != "base"
                        settings.review_lamp_group_scope = mode == "scope"
                        start = time.perf_counter()
                        d = scorer.observed_room(raw, snap)
                        ms = round((time.perf_counter() - start) * 1000)
                        assert d["executed"] is False and d["observed_at"] == snap["observed_at"]
                        actual, proposed, checked, refused = [], [], False, False
                        if d["action"] in ("turn_on", "turn_off"):
                            if d["target"] == "group":
                                proposed = sorted(d["members"])
                                try:
                                    bound = consumer.members(d, snap, {"room_named_lamp_control": True})
                                except ValueError:
                                    refused = True
                                else:
                                    actual = sorted(r["label"] for r in bound)
                                    assert actual == proposed
                                    checked = True
                            elif d["target"] in lamps:
                                actual = proposed = [d["target"]]
                        data[mode] = {
                            "plan": [d["action"] if actual else None, actual], "wall_ms": ms, "group_resolved": checked,
                            "action": d["action"], "proposed": proposed, "consumer_refused": refused,
                        }
                    out.write(json.dumps(data) + "\n")
                    out.flush()


if __name__ == "__main__":
    main()
