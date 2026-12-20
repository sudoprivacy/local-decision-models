"""Offline independent scope and direction review of one proposed lamp action."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np


def load_review(path, digest):
    return _load(path, digest, ("all", "except", "only"))


def load_pair_roles(path, digest):
    """Reject scope projections even though they have the same dimensions."""
    return _load(path, digest, ("first", "second", "both"))


def load_references(path, digest):
    from home_lamp_reference_review import FIELDS, KINDS
    return _load(path, digest, KINDS, operations=FIELDS)


def _load(path, digest, roles, *, operations=("on", "off")):
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Unexpected scope readout")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        result = dict(data)
    labels = [sorted([*roles, "hold"]), sorted([*operations, "hold"]),
              sorted(["hold/hold"] + [s + "/" + d for s in roles for d in operations])]
    for i, items in enumerate(labels):
        if list(result[f"n{i}"]) != items:
            raise ValueError("Unexpected class order")
    for layer in range(1, 4):
        for view in range(3):
            center = result[f"c{layer}{view}"]
            if center.shape != (4096,) or not np.isfinite(center).all():
                raise ValueError("Invalid scope center")
            for i, items in enumerate(labels):
                weight = result[f"w{layer}{view}{i}"]
                if weight.shape != (4096, len(items)) or not np.isfinite(weight).all():
                    raise ValueError("Invalid scope weights")
    for value in result.values():
        value.setflags(write=False)
    return result


def majority(items):
    picks = Counter(item for item in items if item is not None)
    return next((item for item, count in picks.items() if count >= 2), None)


def component_votes(features, model):
    if np.shape(features) != (3, 3, 4096) or not np.isfinite(features).all():
        raise ValueError("Invalid scope features")
    layer_votes = []
    for layer, views in enumerate(features, start=1):
        ballots = []
        for view, hidden in enumerate(views):
            x = hidden - model[f"c{layer}{view}"]
            norm = np.linalg.norm(x)
            if not np.isfinite(norm) or norm <= 1e-9:
                raise ValueError("Invalid feature scale")
            row = []
            for k in range(3):
                logits = (x / norm) @ model[f"w{layer}{view}{k}"]
                if not np.isfinite(logits).all():
                    raise ValueError("Invalid scope scores")
                top = np.flatnonzero(logits == logits.max())
                row.append(str(model[f"n{k}"][top.item()]) if len(top) == 1 else None)
            ballots.append(row)
        layer_votes.append([majority(group) for group in zip(*ballots, strict=True)])
    return tuple(majority(group) for group in zip(*layer_votes, strict=True))


def review_layers(features, model):
    scope, direction, joint = component_votes(features, model)
    return joint if scope and direction and joint == scope + "/" + direction else None


@contextmanager
def capture_review(model, dest, original, text, tokenizer, *, paired=False):
    import threading

    from home_jev_choice_readout import purpose_collector
    from home_utterance_pool import pool, span

    if dest or original:
        raise ValueError("Expected new request buffers")
    collect = purpose_collector.get()
    if collect is None:
        raise ValueError("Requires the original employee purpose pass")
    cache, handles = {}, []
    owner = threading.current_thread()

    def hook(index):
        def save(module, args, output):
            # A paired scene vote traverses the same modules on the sibling
            # thread. Only the purpose thread contributes attribution layers.
            if paired and threading.current_thread() is not owner:
                return
            if index in cache:
                raise ValueError("Duplicate scope layer")
            h = output[0] if isinstance(output, tuple) else output
            cache[index] = h.detach().clone()
        return save

    def finish(hidden, input_ids=None):
        collect(hidden, input_ids)
        bounds = span(tokenizer, input_ids[0].detach().cpu().tolist(), text)
        if len(original) != 1 or dest or set(cache) != {16, 24}:
            raise ValueError("Partial scope coverage")
        dest.extend([pool(cache[i], bounds)[:3] for i in (16, 24)])
        dest.append(original[0])

    token = purpose_collector.set(finish)
    try:
        layers = model.get_base_model().model.language_model.layers
        for i in (16, 24):
            handles.append(layers[i - 1].register_forward_hook(hook(i)))
        yield
    finally:
        purpose_collector.reset(token)
        for handle in handles:
            handle.remove()


def match_reference(text, snapshot, target, action, result, batch):
    from home_lamp_relation import reference_options, relation_questions

    if action not in ("turn_on", "turn_off") or result != "only/" + action.removeprefix("turn_"):
        return False
    lamps = [d for d in snapshot["devices"] if d["product_type"] == 3]
    names = [d.get("display_name", d["label"]) for d in lamps]
    selected = [n for n, d in zip(names, lamps, strict=True) if d["label"] == target]
    if len(selected) != 1:
        return False
    shown = {n: n + "（办公室演示灯）" if d.get("demo_lamp") is True else n
             for n, d in zip(names, lamps, strict=True)}
    choices = reference_options(names, display=shown)
    if not choices:
        return False
    question = relation_questions(text, [shown[n] for n in names], choices)[1]
    votes, _ = batch([question], "member")
    answer, = votes
    return answer == (selected[0],)
