"""Fit low-cost power readouts from frozen 9B states, keeping evaluation labels out of fitting."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from fit_power_polarity import fit_linear
from prepare_power_polarity import INTENTS, SYMBOLS, direction
from score_power_polarity import checked_plan


def load_bank(root, part):
    import torch
    from safetensors import safe_open

    if part not in ("fit", "held"):
        raise ValueError("Unknown feature bank")
    spec = json.loads((root / "design.json").read_bytes())
    raw = (root / (part + ".private.json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec[part]:
        raise ValueError("Source data changed")
    items = json.loads(raw)
    with safe_open(root / (part + ".features.private.safetensors"), framework="pt", device="cpu") as data:
        if data.metadata() != {"source": spec[part], "part": part}:
            raise ValueError("Features were computed for different rows")
        values, sizes = data.get_tensor("vectors"), data.get_tensor("lengths")
    copies = 1 if part == "fit" else 2
    lengths = [len(row["names"]) + 1 for row in items for _ in range(copies)]
    if (not items or sizes.dtype != torch.long or sizes.tolist() != lengths or min(lengths) < 3
            or values.ndim != 2 or len(values) != sum(lengths) or not torch.isfinite(values).all()):
        raise ValueError("Feature bank does not match registered inventories")
    parts = values.split(lengths)
    return [(r, parts[i * copies:(i + 1) * copies]) for i, r in enumerate(items)]


def split_rooms(rows, folds=3):
    """Hold out entire inventories and remove exact wording shared across the split."""
    def key(row):
        return tuple(sorted(row["names"]))

    layouts = sorted(set(key(r) for r, _ in rows))
    if not 2 <= folds <= len(layouts):
        raise ValueError("Expected at least one distinct layout per fold")
    for k in range(folds):
        selected = set(layouts[k::folds])
        validation = [(r, v) for r, v in rows if key(r) in selected]
        texts = {r["text"] for r, _ in validation}
        train = [(r, v) for r, v in rows if key(r) not in selected and r["text"] not in texts]
        if not train:
            raise ValueError("No independent fit rows")
        yield train, validation


def fit_logistic(x, labels, nclasses, penalty):
    """Class-balanced multinomial regression. Fold feature normalization into the saved affine map."""
    import torch

    x = x.detach().float()
    y = torch.tensor(labels, device=x.device, dtype=torch.long)
    counts = y.bincount(minlength=nclasses)
    if (x.ndim != 2 or len(labels) != len(x) or len(counts) != nclasses or not counts.all()
            or not torch.isfinite(x).all() or not 0 < penalty < float("inf")):
        raise ValueError("Incomplete or invalid fit data")
    weights = len(y) / (nclasses * counts[y].float())
    center = weights @ x / weights.sum()
    centered = x - center
    sd = ((weights @ centered.square()) / weights.sum()).sqrt()
    scale = sd.clamp_min(max(sd.median().item() * 0.1, 1e-6)) * x.shape[1] ** 0.5
    z = centered / scale
    w = x.new_zeros((x.shape[1], nclasses), requires_grad=True)
    b = x.new_zeros(nclasses, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=40, max_eval=55, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        cost = torch.nn.functional.cross_entropy(z @ w + b, y, reduction="none")
        loss = weights @ cost + 0.5 * penalty * w.square().sum()
        if not torch.isfinite(loss):
            raise ValueError("Invalid fitting loss")
        loss.backward()
        return loss

    opt.step(closure)
    result = w.detach() / scale[:, None]
    return result.contiguous(), b.detach() - center @ result


def fit(rows, *, loss, relative=False):
    import torch

    if loss not in ("ridge", "logistic"):
        raise ValueError("Unknown readout objective")
    room, room_y, members, member_y = [], [], [], []
    for row, pair in rows:
        # Training rows have exactly one original order. Do not accept a two-order evaluation pair.
        if len(pair) != 1:
            raise ValueError("Training only accepts fit vectors")
        x, = pair
        n = len(row["names"])
        goals = "." * n if row["want"] is None else row["want"]
        if not goals or len(x) != n + 1 or len(goals) != n:
            raise ValueError("Incomplete lamp target")
        room.append(x[0])
        room_y.append(INTENTS.index(direction(goals)))
        part = x[1:]
        if relative:
            part = torch.cat((part, part - part.mean(dim=0)), dim=1)
        members.append(part)
        member_y.extend(SYMBOLS.index(v) for v in goals)

    def solve(x, y, k):
        return fit_linear(x, y, k, 2.0) if loss == "ridge" else fit_logistic(x, y, k, 0.05)

    rw, rb = solve(torch.stack(room), room_y, len(INTENTS))
    lw, lb = solve(torch.cat(members), member_y, len(SYMBOLS))
    result = {"room_weight": rw, "room_bias": rb, "lamp_weight": lw, "lamp_bias": lb}
    if relative:
        direct, diff = lw.chunk(2, dim=0)
        result.update(lamp_weight=(direct + diff).contiguous(), lamp_mean_weight=(-diff).contiguous())
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("Invalid readout fit")
    return result


def predictions(rows, weights):
    """Score all orders. No text or target is available to the prediction step."""
    import torch

    flat = [x for _, views in rows for x in views]
    lengths = [len(x) - 1 for x in flat]
    rooms = torch.stack([x[0] for x in flat])
    lamps = torch.cat([x[1:] for x in flat])
    verbs = rooms @ weights["room_weight"] + weights["room_bias"]
    goals = lamps @ weights["lamp_weight"] + weights["lamp_bias"]
    if "lamp_mean_weight" in weights:
        mean = torch.stack([x[1:].mean(dim=0) for x in flat])
        offsets = mean @ weights["lamp_mean_weight"]
        goals += torch.repeat_interleave(offsets, torch.tensor(lengths), dim=0)
    if not torch.isfinite(verbs).all() or not torch.isfinite(goals).all():
        raise ValueError("Invalid projected score")

    def unique(scores, labels, other):
        distinct = scores.eq(scores.amax(dim=1, keepdim=True)).sum(dim=1).eq(1)
        return [labels[i] if ok else other for i, ok in zip(scores.argmax(dim=1).tolist(), distinct.tolist(), strict=True)]

    intents = unique(verbs, INTENTS, "hold")
    members = unique(goals, SYMBOLS, "?")
    result = []
    i = j = 0
    for _, views in rows:
        votes = []
        for order, _ in enumerate(views):
            signs = "".join(members[j:j + lengths[i]])
            vote = None if "?" in signs else checked_plan(intents[i], signs)
            votes.append((intents[i], vote[::-1] if order and vote else vote))
            j += lengths[i]
            i += 1
        result.append(votes)
    return result


def accepted(votes):
    return votes[0][1] if all(v[1] == votes[0][1] for v in votes) else None


def counts(rows, outputs):
    totals = Counter()
    for (item, _), votes in zip(rows, outputs, strict=True):
        want, got = item["want"], accepted(votes)
        if want is None:
            totals["false_action" if got else "correct_hold"] += 1
        else:
            totals["correct" if got == want else "wrong" if got else "missing"] += 1
    return totals


ARMS = {
    "ridge": ("ridge", False),
    "relative": ("ridge", True),
    "logistic": ("logistic", False),
    "relative_logistic": ("logistic", True),
}


def train(root, out):
    from safetensors.torch import save_file

    rows = load_bank(root, "fit")
    out.mkdir(mode=0o700, exist_ok=False)
    scores = {arm: Counter() for arm in ARMS}
    for i, (development, val) in enumerate(split_rooms(rows)):
        for name, (objective, relative) in ARMS.items():
            weights = fit(development, loss=objective, relative=relative)
            scores[name].update(counts(val, predictions(val, weights)))
        print("fold", i, len(development), len(val), flush=True)
    # Select only on development rooms. Incorrect interventions take priority over coverage.
    best = min(scores, key=lambda k: (scores[k]["false_action"] + scores[k]["wrong"],
                                      scores[k]["false_action"], -scores[k]["correct"]))
    print("validation", json.dumps(scores), "selected", best, flush=True)
    for name, (objective, relative) in ARMS.items():
        weights = fit(rows, loss=objective, relative=relative)
        save_file(weights, str(out / (name + ".safetensors")))
    (out / "fit.json").write_text(json.dumps({"selected": best, "validation": scores}), encoding="utf8")


def evaluate(root, out):
    from safetensors.torch import load_file

    selection = json.loads((out / "fit.json").read_bytes())
    rows = load_bank(root, "held")
    reference = [json.loads(line) for line in (root / "numbered.private.jsonl").read_bytes().splitlines()]
    if [r["i"] for r in reference] != list(range(len(rows))):
        raise ValueError("Incomplete reference")
    result = [{"i": i, "previous": r["previous"], "augmented": r["augmented"]} for i, r in enumerate(reference)]
    for name in ARMS:
        weights = load_file(str(out / (name + ".safetensors")))
        for row, votes in zip(result, predictions(rows, weights), strict=True):
            row[name] = votes
    with (out / "comparison.private.jsonl").open("x", encoding="utf8") as sink:
        for row in result:
            print(json.dumps(row), file=sink)
    print("compared", len(rows), "selected", selection["selected"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["train", "evaluate"])
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (train if args.operation == "train" else evaluate)(args.root, args.out)
