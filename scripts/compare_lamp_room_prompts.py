"""Compare generic instructions and the existing room group catalog on the joint scorer."""

import json
from pathlib import Path

from home_room_selection import room_power_groups
from joint_lamp_decision import ballot, decision, model_request


GUIDANCE = (
    "每盏灯都可保持原状。禁止某个动作不会自动指定相反的动作。"
    "有例外时，让例外保持，按原话决定其余灯的方向。"
    "仅当用户委托现在执行时，才给需要变化的灯指定开或关。"
    "询问、引用、未来安排以及其他设备或属性的要求，按整句选择办理范围。"
)


def room_ballot(text, names, *, catalog):
    row = ballot(text, names)
    if catalog:
        lamps = [{"product_type": 3, "label": name, "display_name": name} for name in names]
        groups = room_power_groups({"devices": lamps})
        state = json.loads(row["state"])
        state["登记灯组及其成员"] = {name: [r["display_name"] for r in members]
                                  for name, members in groups.items()}
        row["state"] = json.dumps(state, ensure_ascii=False)
    return row


def run(root, base, seed):
    import time

    import torch
    import home_joint_swift_plugin as joint
    from home_target_score import digest, load_engine
    from swift.infer_engine import RequestConfig
    from swift.model.decision_head import maybe_load_trained_scoring_head

    spec = json.loads((root / "design.json").read_bytes())
    cases_file = root / "evaluation.private.json"
    if digest(cases_file) != spec["cases"] or digest(Path(__file__)) != spec["scorer"]:
        raise ValueError("Evaluation changed after freezing")
    manifest = json.loads((seed / "training.json").read_bytes())
    adapter = seed / manifest["checkpoint"]
    if any(digest(adapter / name) != sha for name, sha in manifest["candidate"].items()):
        raise ValueError("Unexpected comparison adapter")
    engine = load_engine(base, adapter, model_type=joint.MODEL_TYPE, engine_class=joint.JointEngine)
    if not isinstance(engine.template, joint.JointTemplate) or not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Joint decision template and trained head required")
    engine.template.truncation_strategy = "raise"
    original = joint.SYSTEM
    config = RequestConfig(stream=False)
    cases = json.loads(cases_file.read_bytes())
    with (root / "scores.private.jsonl").open("x", encoding="utf8") as out:
        for task in spec["tasks"]:
            index, arm = task
            case = cases[index]
            joint.SYSTEM = original + (GUIDANCE if arm in ("instructions", "combined") else "")
            answers = []
            for reverse in (False, True):
                names = case["names"][::-1] if reverse else case["names"]
                request = model_request(room_ballot(case["text"], names, catalog=arm in ("catalog", "combined")))
                torch.cuda.synchronize()
                started = time.perf_counter()
                reply, = engine.infer([request], config, use_tqdm=False)
                torch.cuda.synchronize()
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                if isinstance(reply, Exception):
                    raise reply
                scope, goals, plan = decision(reply.choices[0].message.content, names)
                answers.append(dict(scope=scope, goals=goals[::-1] if goals and reverse else goals,
                                    plan=plan[::-1] if plan and reverse else plan, ms=elapsed))
            out.write(json.dumps(dict(index=index, arm=arm, answers=answers)) + "\n")
            out.flush()
    print("completed", len(spec["tasks"]), "case/arm pairs")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("seed", type=Path)
    args = p.parse_args()
    run(args.root, args.base, args.seed)
