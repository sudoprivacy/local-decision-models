"""Fit a separate immediate-power readout on a frozen DGX model and test it in one forward."""
import argparse
import json
import time
from pathlib import Path

from home_target_score import digest
from joint_lamp_decision import ballot, decision, model_request


def fit_readout(features, positive, ridge):
    import torch

    x = features.detach().to(device="cpu", dtype=torch.float64)
    if x.ndim != 2 or not torch.isfinite(x).all() or x.shape[0] != len(positive):
        raise ValueError("Expected a finite feature vector for each training label")
    y = torch.tensor(positive, dtype=x.dtype)
    pos = (y == 1).sum().item()
    neg = (y == 0).sum().item()
    if not pos or not neg or pos + neg != len(y) or not ridge > 0:
        raise ValueError("Both outcomes and a positive regularizer are required")
    # Equal total weight per class. Centering gives the intercept zero penalty.
    weight = torch.where(y > 0, len(y) / (2 * pos), len(y) / (2 * neg)).to(x)
    mu = (weight @ x) / weight.sum()
    center = x - mu
    std = ((weight @ center.square()) / weight.sum()).sqrt()
    scale = std.clamp_min(max(1e-6, std.median().item() * 0.1)) * x.size(1) ** 0.5
    weighted = (center / scale) * weight.sqrt()[:, None]
    labels = (2 * y - 1) * weight.sqrt()
    gram = weighted @ weighted.T
    gram.diagonal().add_(ridge)
    vector = (weighted.T @ torch.linalg.solve(gram, labels)) / scale
    return vector.float(), (-mu.dot(vector)).float()


def power_plan(members, immediate):
    return members if immediate and members and set(members) != {"."} else None


def run(root, base, seed, scope_file=None):
    import torch
    from safetensors.torch import load_file, save_file
    from swift.infer_engine import RequestConfig
    from swift.model.decision_head import get_scoring_head, maybe_load_trained_scoring_head

    import home_joint_swift_plugin as joint
    from home_target_score import load_engine

    spec = json.loads((root / "design.json").read_bytes())
    for key in (("held",) if scope_file else ("fit", "held")):
        if digest(root / (key + ".private.json")) != spec[key]:
            raise ValueError("Frozen input changed")
    model_manifest = json.loads((seed / "training.json").read_bytes())
    adapter = seed / model_manifest["checkpoint"]
    if any(digest(adapter / k) != v for k, v in model_manifest["candidate"].items()):
        raise ValueError("Parent adapter mismatch")
    engine = load_engine(base, adapter, model_type=joint.MODEL_TYPE, engine_class=joint.JointEngine)
    if not isinstance(engine.template, joint.JointTemplate) or not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Expected the registered joint template and trained head")
    engine.template.truncation_strategy = "raise"
    head = get_scoring_head(engine.model)
    if not isinstance(head, joint.JointHead):
        raise ValueError("Unexpected decision head")
    config = RequestConfig(stream=False)
    weight = bias = None
    readout = []

    def observe(module, args):
        states, _, meta = args
        if not meta["readout_positions"] or set(meta["record_index"]) != {0} or states.shape[0] != 1:
            raise ValueError("One whole request and its positional decision fields required")
        rows, cols = module._readout_positions([0], {**meta, "readout_positions": meta["readout_positions"][:1]},
                                                states.shape[1], states.device)
        feature = states[rows, cols].squeeze(0).detach().float()
        readout.append(feature if weight is None else feature.dot(weight) + bias)

    def score(text, names):
        readout.clear()
        request = model_request(ballot(text, names))
        torch.cuda.synchronize()
        start = time.monotonic()
        result, = engine.infer([request], config, use_tqdm=False)
        torch.cuda.synchronize()
        ms = 1000 * (time.monotonic() - start)
        if isinstance(result, Exception):
            raise result
        value, = readout
        return decision(result.choices[0].message.content, names), value, round(ms, 2)

    handle = head.register_forward_pre_hook(observe)
    try:
        if scope_file is None:
            features, labels = [], []
            for item in json.loads((root / "fit.private.json").read_bytes()):
                _, feature, _ = score(item["text"], item["names"])
                features.append(feature.cpu())
                labels.append(item["immediate_power"])
            cpu_weight, cpu_bias = fit_readout(torch.stack(features), labels, spec["ridge"])
            save_file({"weight": cpu_weight, "bias": cpu_bias.reshape(1)}, str(root / "scope.safetensors"))
            print("fitted", len(features), cpu_weight.numel(), flush=True)
        else:
            if digest(scope_file) != spec["scope_sha"]:
                raise ValueError("Frozen scope weights changed")
            fitted = load_file(str(scope_file))
            cpu_weight, cpu_bias = fitted["weight"], fitted["bias"].reshape(())
        weight, bias = cpu_weight.cuda(), cpu_bias.cuda()
        with (root / "result.private.jsonl").open("x", encoding="utf8") as out:
            for index, row in enumerate(json.loads((root / "held.private.json").read_bytes())):
                results = {}
                for order in ("original", "reversed"):
                    names = row["names"] if order == "original" else row["names"][::-1]
                    (scope, members, original_plan), value, ms = score(row["text"], names)
                    if order == "reversed":
                        members = members[::-1] if members else None
                        original_plan = original_plan[::-1] if original_plan else None
                    margin = value.item()
                    results[order] = {"scope": scope, "members": members, "original_plan": original_plan,
                                      "plan": power_plan(members, margin > spec["threshold"]),
                                      "margin": margin, "ms": ms}
                out.write(json.dumps({"i": index, **results}) + "\n")
                out.flush()
    finally:
        handle.remove()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("seed", type=Path)
    p.add_argument("--scope-file", type=Path)
    o = p.parse_args()
    run(o.root, o.base, o.seed, o.scope_file)
