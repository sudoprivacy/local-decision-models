"""Fit request polarity and individual lamp goals on one frozen joint-model forward pass."""

import argparse
import json
import time
from pathlib import Path

from home_target_score import digest
from joint_lamp_decision import ballot, decision, model_request
from prepare_power_polarity import INTENTS, SYMBOLS, direction
from score_power_polarity import projected_plans


def fit_linear(x, labels, nclasses, ridge):
    import torch

    x = x.float()
    classes = torch.tensor(labels, device=x.device, dtype=torch.long)
    counts = classes.bincount(minlength=nclasses)
    if len(counts) != nclasses or not counts.all() or not torch.isfinite(x).all() or ridge <= 0:
        raise ValueError("Incomplete or invalid fit data")
    weights = len(labels) / (nclasses * counts[classes].float())
    center = (weights @ x) / weights.sum()
    centered = x - center
    std = ((weights @ centered.square()) / weights.sum()).sqrt()
    scale = std.clamp_min(max(std.median().item() * 0.1, 1e-6)) * x.shape[1] ** 0.5
    z = centered / scale * weights.sqrt()[:, None]
    y = torch.nn.functional.one_hot(classes, nclasses).float()
    intercept = (weights @ y) / weights.sum()
    gram = z @ z.T
    gram.diagonal().add_(ridge)
    coefficients = (z.T @ torch.linalg.solve(gram, (y - intercept) * weights.sqrt()[:, None])) / scale[
        :, None
    ]
    return coefficients.contiguous(), intercept - center @ coefficients


def run(root, base, seed, scope_weights):
    import torch
    from safetensors.torch import load_file, save_file
    from swift.infer_engine import RequestConfig
    from swift.model.decision_head import get_scoring_head, maybe_load_trained_scoring_head

    import home_joint_swift_plugin as joint
    from home_target_score import load_engine

    spec = json.loads((root / "design.json").read_bytes())
    for key in ("fit", "held"):
        if digest(root / (key + ".private.json")) != spec[key]:
            raise ValueError("Frozen data changed")
    manifest = json.loads((seed / "training.json").read_bytes())
    adapter = seed / manifest["checkpoint"]
    if any(digest(adapter / k) != v for k, v in manifest["candidate"].items()):
        raise ValueError("Unexpected adapter")
    engine = load_engine(base, adapter, model_type=joint.MODEL_TYPE, engine_class=joint.JointEngine)
    if not isinstance(engine.template, joint.JointTemplate) or not maybe_load_trained_scoring_head(
        engine.model, str(adapter)
    ):
        raise ValueError("Expected trained joint template and head")
    engine.template.truncation_strategy = "raise"
    head = get_scoring_head(engine.model)
    if not isinstance(head, joint.JointHead):
        raise ValueError("Expected positional joint head")
    config = RequestConfig(stream=False)
    captured = []

    def observe(module, args):
        states, _, meta = args
        indices = meta["record_index"]
        if set(indices) != {0} or states.shape[0] != 1:
            raise ValueError("One complete room at a time is required")
        batches, columns = module._readout_positions(indices, meta, states.shape[1], states.device)
        captured.append(states[batches, columns].detach().float())

    def extract(raw, names):
        captured.clear()
        request = model_request(ballot(raw, names))
        (result,) = engine.infer([request], config, use_tqdm=False)
        if isinstance(result, Exception):
            raise result
        (features,) = captured
        if features.shape[0] != len(names) + 1:
            raise ValueError("Missing room or per-device feature")
        return decision(result.choices[0].message.content, names), features

    handle = head.register_forward_pre_hook(observe)
    try:
        loc = load_file(str(scope_weights))
        previous = loc["weight"].cuda()
        old_bias = loc["bias"].cuda().reshape(())
        room_features, room_y, lamp_features, lamp_y = [], [], [], []
        training = json.loads((root / "fit.private.json").read_bytes())
        for item in training:
            names = item["names"]
            _, features = extract(item["text"], names)
            goal = item["want"] or "." * len(names)
            room_features.append(features[0])
            room_y.append(INTENTS.index(direction(goal)))
            lamp_features.append(features[1:])
            lamp_y.extend(SYMBOLS.index(k) for k in goal)
        rw, rb = fit_linear(torch.stack(room_features), room_y, len(INTENTS), spec["ridge"])
        lw, lb = fit_linear(torch.cat(lamp_features), lamp_y, len(SYMBOLS), spec["ridge"])
        weights = dict(room_weight=rw, room_bias=rb, lamp_weight=lw, lamp_bias=lb)
        save_file({k: v.cpu() for k, v in weights.items()}, str(root / "polarity.safetensors"))
        print("fit", len(room_y), len(lamp_y), flush=True)
        with (root / "result.private.jsonl").open("x", encoding="utf8", buffering=1) as out:
            for i, item in enumerate(json.loads((root / "held.private.json").read_bytes())):
                row = {"i": i}
                for order in ("original", "reversed"):
                    names = item["names"] if order == "original" else item["names"][::-1]
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    (_, members, raw), features = extract(item["text"], names)
                    intent, checked, fitted = projected_plans(features, members, weights)
                    old_immediate = (features[0] @ previous + old_bias).item() > 0
                    old = members if old_immediate and members and direction(members) != "hold" else None
                    plans = {"original_plan": raw, "previous": old, "checked": checked, "fitted": fitted}
                    torch.cuda.synchronize()
                    row[order] = {k: v[::-1] if v and order == "reversed" else v for k, v in plans.items()}
                    row[order].update(intent=intent, ms=round(1000 * (time.monotonic() - start), 2))
                print(json.dumps(row), file=out)
    finally:
        handle.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "base", "seed"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--scope-weights",
        type=Path,
        default=Path("/scope.safetensors"),
        help="Previously frozen immediate-scope weights for paired comparison",
    )
    args = parser.parse_args()
    run(args.root, args.base, args.seed, args.scope_weights)
