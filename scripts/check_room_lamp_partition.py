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


def groups_for_check(args):
    first = room()
    yield "original", first, cases(), (False, True)
    alternate = room()
    rows = [r for r in alternate["devices"] if r["product_type"] == 3]
    for r, name in zip(rows, ("壁灯1", "阅读灯", "壁灯2", "吊灯"), strict=True):
        r["display_name"] = name
        r.pop("demo_lamp", None)
    yield "fresh", alternate, fresh_cases(), (False, True)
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
                    for enabled in (False, True) if i % 2 == 0 else (True, False):
                        settings.review_lamp_partition = enabled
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
                        data["review" if enabled else "base"] = {
                            "plan": [d["action"] if actual else None, actual], "wall_ms": ms, "group_resolved": checked,
                            "action": d["action"], "proposed": proposed, "consumer_refused": refused,
                        }
                    out.write(json.dumps(data) + "\n")
                    out.flush()


if __name__ == "__main__":
    main()
