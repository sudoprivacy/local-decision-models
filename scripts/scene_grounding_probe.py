"""Frozen scene-intent features for paired, offline scene-grounding experiments."""

import json
from contextlib import contextmanager

import numpy as np


def spans(tokenizer, ids, state):
    decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    original = json.dumps(state, ensure_ascii=False)
    if decoded.count(original) != 1:
        raise ValueError("Expected one complete scene input")
    start = decoded.index(original)
    encoded = tokenizer(decoded, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != ids or len(encoded["offset_mapping"]) != len(ids):
        raise ValueError("Scene prompt changed on tokenization")
    parts = []
    for k, text in state.items():
        field = json.dumps(k, ensure_ascii=False) + ": "
        value = json.dumps(text, ensure_ascii=False)
        a = start + original.index(field + value) + len(field)
        b = a + len(value)
        offsets = encoded["offset_mapping"]
        indices = [i for i, (left, right) in enumerate(offsets) if left < b and right > a]
        if not indices or offsets[indices[0]][0] > a or offsets[indices[-1]][1] < b:
            raise ValueError("Incomplete scene field")
        parts.append((indices[0], indices[-1] + 1))
    return parts


@contextmanager
def capture(model, tokenizer, state, features):
    """Observe the unmodified single-request intent pass. No extra model questions."""
    import torch
    from home_jev_choice_readout import purpose_collector

    if features or purpose_collector.get() is not None:
        raise ValueError("Scene experiment expects an isolated scorer")
    cache, handles = {}, []

    def store(layer):
        def save(module, args, out):
            if layer in cache:
                raise ValueError("Multiple forwards")
            cache[layer] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        return save

    def finish(hidden, input_ids=None):
        if features or input_ids.ndim != 2 or len(input_ids) != 1 or set(cache) != {16, 24}:
            raise ValueError("Expected a single scene-intent pass")
        words, scene = spans(tokenizer, input_ids[0].detach().cpu().tolist(), state)
        rows = []
        for h in (cache[16], cache[24], hidden):
            if h.shape[:2] != input_ids.shape:
                raise ValueError("Scene positions differ")
            vectors = [h[0, -1].float()]
            for start, end in (words, scene):
                tokens = h[0, start:end].float()
                vectors.append(torch.nn.functional.normalize(tokens, dim=-1).mean(dim=0))
            rows.append(torch.stack(vectors))
        features.append(torch.stack(rows).detach().cpu().numpy().copy())

    token = purpose_collector.set(finish)
    try:
        layers = model.get_base_model().model.language_model.layers
        for level in (16, 24):
            handles.append(layers[level - 1].register_forward_hook(store(level)))
        yield
    finally:
        purpose_collector.reset(token)
        for handle in handles:
            handle.remove()


def paired_scores(training, labels, held):
    """Four classes plus a separate regression for the full, immediate request."""
    names = ("now", "version", "partial", "other")
    if len(training) != len(labels) or set(labels) != set(names):
        raise ValueError("Expected all and only the four synthetic categories")
    data = np.concatenate([training, held]).astype(np.float32)
    if data.ndim != 4 or data.shape[1:3] != (3, 3) or not np.isfinite(data).all():
        raise ValueError("Invalid features")
    n = len(training)
    target = np.array([[float(y == k) for k in names] + [1 if y == "now" else -1] for y in labels], np.float64)
    data -= data[:n].mean(axis=0, keepdims=True)
    norms = np.linalg.norm(data, axis=-1, keepdims=True)
    if np.any(norms <= 1e-9):
        raise ValueError("Degenerate features")
    data /= norms
    result = []
    for layer in range(3):
        # The complete prompt and the contextual catalog carry the name relation.
        # The utterance carries the action, speaker and exceptions.
        x = data[:, layer].reshape(len(data), -1)
        kernel = (x @ x[:n].T).astype(np.float64) / 3
        reg = kernel[:n] + np.eye(n) * 0.05
        scores = kernel[n:] @ np.linalg.solve(reg, target)
        if not np.isfinite(scores).all():
            raise ValueError("Invalid scene scores")
        result.append(scores)
    return np.stack(result, axis=1)


def vote(scores):
    """Only record candidate agreement. Never grant authority or determine hardware writes."""
    if np.shape(scores) != (3, 5) or not np.isfinite(scores).all():
        raise ValueError("Invalid readout")
    approve = (scores[:, 0] > scores[:, 1:4].max(axis=1)) & (scores[:, 4] > 0.0)
    return int(approve.sum())
