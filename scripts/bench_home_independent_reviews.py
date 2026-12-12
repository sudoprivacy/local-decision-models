"""Compare serial and batched reviews with one resident scorer and synthetic observations."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def room():
    devices = []

    def add(label, kind, state, **identity):
        devices.append(dict(label=label, product_type=kind, online=True, state=state, **identity))

    for i, name in enumerate(("灯带1", "筒灯", "灯带2", "射灯"), 1):
        add(
            f"色温灯{i}",
            3,
            {"power": i in (2, 4), "brightness_percent": 80, "color_temperature_kelvin": 4000},
            display_name=name,
            **({"demo_lamp": True} if i == 2 else {}),
        )
    add("窗帘1", 6, {"position_percent": 10, "target_position_percent": 10, "travel_calibrated": True})
    for i in range(4):
        add(f"开关面板{i + 1}", 13, {"channel_power": {"1": False} if i < 2 else {"1": False, "2": False}})
    for i in range(2):
        add(f"双路继电器{i + 1}", 7, {"channel_power": {"1": False, "2": True}})
        add(f"传感器{i + 1}", 138, {"motion_detected": False, "illuminance_lux": 68})
    return {
        "devices": devices,
        "observed_at": "2026-12-01T08:00:00Z",
        "completed_power_changes": [],
        "latest_change": None,
    }


def scenarios():
    return [
        ("all", "room", "关闭所有灯"),
        ("strips", "room", "打开所有灯带"),
        ("subset", "room", "两个灯带都打开，筒灯和射灯保持原样。"),
        ("exclude", "room", "除了灯带，其他灯都关闭。"),
        ("room-full", "room", "把办公室窗帘开到100%"),
        ("room-five", "room", "把窗帘开度设为5%"),
        ("room-hold", "room", "先别把窗帘拉到100%"),
        ("field-full", "field", "把办公室窗帘开到100%"),
        ("field-five", "field", "把窗帘开度设为5%"),
        ("field-help", "field", "解释一下怎么把窗帘打开到100%，先别动。"),
    ]


def scorer_settings(args):
    return SimpleNamespace(
        **vars(args),
        demo_database=args.output.parent / "synthetic_brightness.sqlite",
        idle_seconds=0,
        expand_nf4=True,
        last_token_readout=True,
        prefill_graph=True,
        choice_readout=True,
        score_request_purpose=True,
        relation_members=True,
        review_room_inventory=True,
        ground_room_panel=True,
        ground_room_kelvin=True,
        review_room_adjustments=True,
        score_room_reads_together=True,
        retain_room_v3=True,
    )


def main():
    import home_target_score
    from home_decision_provider import Scorer

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-model", "adapter", "purpose-adapter", "member-adapter", "bundle", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--row-id", required=True)
    parser.add_argument("--repeats", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    settings = scorer_settings(args)
    scorer = Scorer(settings)
    scorer.ensure_loaded()
    original = home_target_score.score_option_rows
    traces = []

    def trace(engine, rows):
        results, elapsed = original(engine, rows)
        role = scorer.room_adapters.active
        inputs = [
            hashlib.sha256(json.dumps([role, r], ensure_ascii=False).encode()).hexdigest() for r in rows
        ]
        traces.append({"inputs": inputs, "elapsed_ms": round(elapsed, 2)})
        return results, elapsed

    motor = {"online": True, "calibrated": True, "position": 10, "target": 10}
    snapshot = room()
    with (
        patch.object(home_target_score, "score_option_rows", trace),
        args.output.open("x", encoding="utf-8") as sink,
    ):
        for repeat in range(args.repeats + 1):
            for index, (case, entry, text) in enumerate(scenarios()):
                for batched in (False, True) if (repeat + index) % 2 == 0 else (True, False):
                    settings.batch_independent_reviews = batched
                    traces.clear()
                    start = time.perf_counter()
                    if entry == "room":
                        result = scorer.observed_room(text, snapshot)
                    else:
                        result = scorer.observed_curtain(text, motor)
                    ms = (time.perf_counter() - start) * 1000
                    assert result["executed"] is False
                    row = dict(
                        case=case,
                        repeat=repeat,
                        batched=batched,
                        elapsed_ms=round(ms, 2),
                        calls=list(traces),
                        reported_ms=result.pop("inference_ms"),
                        decision=result,
                    )
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                    sink.flush()


if __name__ == "__main__":
    main()
