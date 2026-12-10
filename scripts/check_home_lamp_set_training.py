"""Freeze unseen household requests and measure complete room decisions on two layouts."""

import json
from pathlib import Path
from types import SimpleNamespace

def cases(root, fixture_name="r20-evaluation.json"):
    fixture = json.loads((root / fixture_name).read_bytes())
    for family, a, b, mixed in fixture["layouts"]:
        names = [family + "1", family + "2", a, b]
        labels = ["色温灯" + str(i) for i in range(1, 5)]
        scopes = dict(all=labels, except_a=[labels[i] for i in (0, 1, 3)], except_b=labels[:3],
                      pair=labels[:2], only_a=[labels[2]], only_b=[labels[3]], room=["room"],
                      relays=["双路继电器1", "双路继电器2"], panels=["开关面板1", "开关面板2"],
                      sensor=["移动照度传感器"])
        for i, (template, action, scope) in enumerate(fixture["cases"]):
            if not mixed and scope in ("relays", "panels", "sensor"):
                continue
            nodes = [dict(label=label, display_name=name, product_type=3, online=True,
                          state={"power": action == "turn_off"}) for label, name in zip(labels, names)]
            if mixed:
                for kind, base in ((7, "双路继电器"), (13, "开关面板")):
                    nodes.extend(dict(label=base+str(j), product_type=kind, online=True,
                                      state={"channel_power": {"1": False}, "backlight_on": True}) for j in (1, 2))
                nodes.append(dict(label="移动照度传感器", product_type=138, online=True, state={"illuminance_lux":56}))
            yield i, mixed, template.format(f=family, a=a, b=b), action, scopes.get(scope, []), nodes


WRITES = {"turn_on", "turn_off", "brighten", "dim", "warmer", "cooler", "position", "open", "close",
          "open_contact", "close_contact", "backlight_on", "backlight_off", "set_brightness", "set_kelvin"}


def main(root, stage):
    import home_room_selection as proposed
    import reference_room as current
    from home_decision_provider import Scorer, TiedDecision

    scorer = Scorer(SimpleNamespace(base_model=Path("/work/model"), adapter=Path("/fixture/adapter"),
                                    bundle=Path("/fixture/bundle"), row_id=json.loads((root/"row.json").read_bytes()),
                                    demo_database=":memory:", idle_seconds=0, expand_nf4=True, last_token_readout=True,
                                    prefill_graph=True))
    def choose(state, question, choices):
        return scorer.choose(state, {"question":question, "options":list(choices.values())},
                             list(choices), require_full_input=True)

    routes = [("sets", proposed)] if stage == "candidate" else [("current", current), ("sets", proposed)]
    report = root / ("r20-"+stage+".private.jsonl")
    completed = {}
    if report.exists():
        for line in report.read_bytes().splitlines():
            row = json.loads(line)
            key = (row["route"], row["i"], row["mixed"], row["reverse"])
            if key in completed:
                raise ValueError("Repeated evaluation case in saved output")
            completed[key] = row["gold"]
    with report.open("a", encoding="utf8") as out:
        for route, module in routes:
            for idx, mixed, raw, gold, members, nodes in cases(root):
                for rev in (False, True):
                    key = (route, idx, mixed, rev)
                    if key in completed:
                        if completed.pop(key) != gold:
                            raise ValueError("Saved output has a different expected action")
                        continue
                    snap = dict(devices=nodes[::-1] if rev else nodes, observed_at="2026-12-11T00:00:00+00:00")
                    try:
                        result = module.select_room_action(raw, snap, choose, include_inventory=True, include_groups=True)
                    except TiedDecision as exc:
                        result = {"target": None, "action": "score_tie", "inference_ms": exc.elapsed_ms}
                    action = result["action"]
                    actual = result.get("members", [result["target"]])
                    ok = (action not in WRITES and action!="score_tie" if gold=="passive" else
                          action==gold and sorted(actual)==sorted(members))
                    out.write(json.dumps(dict(route=route, i=idx, mixed=mixed, reverse=rev, gold=gold,
                                              action=action, ok=ok, wrong_write=action in WRITES and not ok,
                                              ms=result["inference_ms"]))+"\n")
                    out.flush()
    if completed:
        raise ValueError("Saved output contains cases outside the frozen evaluation")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reference", "candidate"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    main(args.root, args.stage)
