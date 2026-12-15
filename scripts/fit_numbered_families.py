"""Fit two small readouts against frozen features, then check both orders of every room."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from family_context import with_family_context
from fit_power_polarity import fit_linear
from home_target_score import digest, load_engine
from joint_lamp_decision import ballot, decision, model_request
from prepare_power_polarity import INTENTS, SYMBOLS, direction
from score_power_polarity import projected_plans


def save_vectors(root, part, rows, fingerprint):
    """Persist only in the private job directory. Keep the original per-room lengths."""
    import torch
    from safetensors.torch import save_file

    path = root / (part + ".features.private.safetensors")
    if part not in ("fit", "held") or not rows or path.exists():
        raise ValueError("Expected a new private feature bank")
    if any(x.ndim != 2 or len(x) < 2 or x.shape[1] != rows[0].shape[1] for x in rows):
        raise ValueError("Unexpected readout feature shape")
    values = torch.cat(rows).detach().cpu().float().contiguous()
    if not torch.isfinite(values).all():
        raise ValueError("Invalid readout values")
    save_file({"lengths": torch.tensor([len(x) for x in rows]), "vectors": values}, str(path),
              metadata={"source": fingerprint, "part": part})
    print("features", part, len(rows), digest(path), flush=True)


def model_rows(items):
    return [model_request(with_family_context(ballot(item["text"], item["names"]), item["names"], "state"))
            for item in items]


def fit_readouts(rows, ridge):
    import torch

    room, room_target, lamps, lamp_target = [], [], [], []
    for item, features in rows:
        goals = item["want"] or "." * len(item["names"])
        if len(goals) != len(features) - 1:
            raise ValueError("Incomplete targets")
        room.append(features[0])
        room_target.append(INTENTS.index(direction(goals)))
        lamps.append(features[1:])
        lamp_target.extend(SYMBOLS.index(s) for s in goals)
    rw, rb = fit_linear(torch.stack(room), room_target, len(INTENTS), ridge)
    lw, lb = fit_linear(torch.cat(lamps), lamp_target, len(SYMBOLS), ridge)
    return {"room_weight": rw, "room_bias": rb, "lamp_weight": lw, "lamp_bias": lb}


def swapped_readouts(previous, augmented):
    """Cross the two fits without scoring a new prompt or selecting by the test labels."""
    required = {"room_weight", "room_bias", "lamp_weight", "lamp_bias"}
    if previous.keys() != required or augmented.keys() != required:
        raise ValueError("Incomplete room or per-lamp readout")
    if any(previous[k].shape != augmented[k].shape for k in required):
        raise ValueError("Cannot compare readouts with different dimensions")
    return {
        name: {k: (room if k.startswith("room_") else lamp)[k] for k in previous}
        for name, room, lamp in (("prior_room", previous, augmented), ("prior_members", augmented, previous))
    }


def run(root, base, seed, previous, expected, compare_layers=False, prefill_graph=False, choice_readout=False,
        save_features=False, share_power_options=False):
    import torch
    from safetensors.torch import load_file, save_file
    from swift.infer_engine import RequestConfig
    from swift.model.decision_head import get_scoring_head, maybe_load_trained_scoring_head

    import home_joint_swift_plugin as joint

    spec = json.loads((root / "design.json").read_bytes())
    for key in ("fit", "held"):
        if digest(root / (key + ".private.json")) != spec[key]:
            raise ValueError("Frozen sample digest changed")
    if share_power_options and compare_layers:
        raise ValueError("Cannot swap projections between different model input layouts")
    if digest(previous) != expected:
        raise ValueError("Unexpected reference readout")
    meta = json.loads((seed / "training.json").read_bytes())
    adapter = seed / meta["checkpoint"]
    required = {"adapter_model.safetensors", "adapter_config.json", "scoring_head.safetensors"}
    if not required.issubset(meta["candidate"]) or any(
        digest(adapter / k) != v for k, v in meta["candidate"].items()
    ):
        raise ValueError("Unexpected model checkpoint")
    training = json.loads((root / "fit.private.json").read_bytes())
    held = json.loads((root / "held.private.json").read_bytes())
    if spec["original_count"] + spec["extra_count"] != len(training):
        raise ValueError("Incorrect fit size")
    engine = load_engine(base, adapter, model_type=joint.MODEL_TYPE, engine_class=joint.JointEngine)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("Missing trained readout")
    if prefill_graph:
        from home_prefill_graph import enable_prefill_graph

        enable_prefill_graph(engine.model)
    if choice_readout:
        from home_joint_choice_readout import enable_joint_choice_readout

        enable_joint_choice_readout(engine.model)
    if share_power_options:
        if not isinstance(engine.template, joint.JointTemplate):
            raise ValueError("Shared options require the ordered joint lamp template")
        engine.template.share_power_options = True
    engine.template.truncation_strategy = "raise"
    engine.max_batch_size = 2
    head = get_scoring_head(engine.model)
    config = RequestConfig(stream=False)
    captured = []
    lengths = []

    def observe(module, args):
        states, _, meta = args
        if share_power_options:
            lengths.extend(meta.get("seq_lens") or [states.shape[1]] * states.shape[0])
        rows, positions = module._readout_positions(meta["record_index"], meta, states.shape[1], states.device)
        for idx in range(states.shape[0]):
            captured.append(states[idx, positions[rows == idx]].detach().float())

    def extract(items):
        captured.clear()
        lengths.clear()
        responses = engine.infer(model_rows(items), config, use_tqdm=False)
        results = []
        for item, response, features in zip(items, responses, captured, strict=True):
            if isinstance(response, Exception):
                raise response
            if len(features) != 1 + len(item["names"]):
                raise ValueError("Incomplete member features")
            decision(response.choices[0].message.content, item["names"])
            results.append(features)
        return results

    hook = head.register_forward_pre_hook(observe)
    try:
        train = []
        for i in range(0, len(training), 2):
            pair = training[i:i + 2]
            train.extend(zip(pair, extract(pair), strict=True))
            if i % 50 == 0:
                print("training", len(train), flush=True)
        if save_features:
            save_vectors(root, "fit", [x for _, x in train], spec["fit"])
        # A head fitted on the old repeated options is not calibrated for the shorter form.
        heads = {} if share_power_options else {"previous": load_file(str(previous), device="cuda")}
        for name, count in (("aligned", spec["original_count"]), ("augmented", len(training))):
            heads[name] = fit_readouts(train[:count], spec["ridge"])
            path = root / (name + ".safetensors")
            save_file({k: v.cpu() for k, v in heads[name].items()}, str(path))
            heads[name] = load_file(str(path), device="cuda")
            print("fit", name, count, digest(path), flush=True)
        del train
        if compare_layers:
            for name, weights in swapped_readouts(heads["previous"], heads["augmented"]).items():
                path = root / (name + ".safetensors")
                save_file({k: v.cpu().contiguous() for k, v in weights.items()}, str(path))
                heads[name] = load_file(str(path), device="cuda")
                print("crossed", name, digest(path), flush=True)
        bank = []
        with (root / "numbered.private.jsonl").open("x", encoding="utf8", buffering=1) as f:
            for i, item in enumerate(held):
                pair = [item, {**item, "names": item["names"][::-1]}]
                torch.cuda.synchronize()
                start = perf_counter()
                vectors = extract(pair)
                if save_features:
                    bank.extend(x.cpu() for x in vectors)
                torch.cuda.synchronize()
                row = {"i": i, "ms": round((perf_counter() - start) * 1000)}
                if share_power_options:
                    row["lengths"] = [int(n) for n in lengths]
                for name, weights in heads.items():
                    values = [projected_plans(x, None, weights) for x in vectors]
                    row[name] = [[a, b[::-1] if j and b else b] for j, (a, _, b) in enumerate(values)]
                print(json.dumps(row), file=f)
                if i % 50 == 0:
                    print("evaluation", i + 1, row["ms"], flush=True)
        if save_features:
            save_vectors(root, "held", bank, spec["held"])
        print("scored", len(held), flush=True)
    finally:
        hook.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "base", "seed", "previous"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("expected")
    parser.add_argument("--prefill-graph", action="store_true")
    parser.add_argument("--choice-readout", action="store_true")
    parser.add_argument("--share-power-options", action="store_true",
                        help="Use one answer key for the complete ordered lamp form, then refit projections.")
    parser.add_argument("--compare-layers", action="store_true",
                        help="Evaluate earlier room intent with new member scores and the reverse on the same features")
    parser.add_argument("--save-features", action="store_true",
                        help="Save private fit and held vectors separately for readout experiments.")
    options = parser.parse_args()
    run(**vars(options))
