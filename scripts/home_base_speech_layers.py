"""Observe the user's exact text and the scoring position in a single offline 9B pass."""

import json
from contextlib import contextmanager
from math import isfinite
from statistics import median

import home_base_pair_readout as paired
import home_base_readout as linear
import home_base_speech_vote as speech
import torch
from home_base_prepare import encoded, sha

VERSION = "home.offline.speech-layers.v1"
LAYERS = (16, 24)
VIEWS = ("choice", "last_word", "mean")


def combine(margins):
    """Median within each layer, then across layers. A nonpositive value vetoes."""
    if (
        type(margins) not in (tuple, list)
        or len(margins) != (len(LAYERS) + 1) * len(VIEWS)
        or any(type(v) not in (int, float) or not isfinite(v) for v in margins)
    ):
        raise ValueError("invalid_speech_views")
    width = len(VIEWS)
    return median(median(margins[i : i + width]) for i in range(0, len(margins), width))


def contract(kit, layer, view):
    if layer not in (*LAYERS, "final") or view not in VIEWS:
        raise ValueError("unknown_speech_view")
    return sha(encoded([VERSION, speech.contract(kit), layer, view]))


def _columns(features, kit):
    if (
        not isinstance(features, torch.Tensor)
        or features.ndim != 4
        or features.shape[1:3] != (len(LAYERS) + 1, len(VIEWS))
        or features.layout != torch.strided
        or features.device.type != "cpu"
        or not features.is_floating_point()
    ):
        raise ValueError("invalid_speech_features")
    for i, layer in enumerate((*LAYERS, "final")):
        for j, view in enumerate(VIEWS):
            yield features[:, i, j], contract(kit, layer, view)


def fit(features, labels, *, kit):
    """Use only adjacent training contrasts. Never tune the threshold on test data."""
    return tuple(paired.fit(column, labels, contract=key).paired for column, key in _columns(features, kit))


def margins(models, features, *, kit):
    """Apply every readout to its own layer and position, in the frozen order."""
    if (
        type(models) is not tuple
        or len(models) != (len(LAYERS) + 1) * len(VIEWS)
        or any(not isinstance(m, linear.Readout) for m in models)
    ):
        raise ValueError("invalid_speech_models")
    scores = [
        model.margins(column, key)
        for model, (column, key) in zip(models, _columns(features, kit), strict=True)
    ]
    return [combine(row) for row in zip(*scores, strict=True)]


def span(tokenizer, ids, text):
    """Return a token slice only after an exact round-trip, including JSON escaping."""
    prompt = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    frame = json.dumps(speech.question(text)[0], ensure_ascii=False)
    if prompt.count(frame) != 1:
        raise ValueError("missing_unique_speech_frame")
    start = prompt.index(frame) + len('{"用户原话": "')
    end = prompt.index(frame) + len(frame) - 2
    record = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = record["offset_mapping"]
    if record["input_ids"] != ids or len(offsets) != len(ids):
        raise ValueError("changed_speech_tokens")
    indices = [i for i, (left, right) in enumerate(offsets) if left < end and right > start]
    cursor = start
    for i in indices:
        left, right = offsets[i]
        if left > cursor:
            raise ValueError("incomplete_speech_span")
        cursor = max(cursor, right)
    if cursor < end or not indices or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError("incomplete_speech_span")
    return indices[0], indices[-1] + 1


def _views(hidden, bounds, choice):
    rows = []
    for row, (start, end) in enumerate(bounds):
        part = hidden[row, start:end].float()
        mean = torch.nn.functional.normalize(part, dim=-1).mean(dim=0)
        rows.append(torch.stack((choice[row].float(), part[-1], mean)))
    result = torch.stack(rows).detach().cpu()
    if not result.isfinite().all():
        raise ValueError("nonfinite_speech_layer")
    return result


@contextmanager
def observe(model, head, tokenizer, rows):
    """Capture private [batch, layer, view, width] data without modifying the score."""
    if model.training or head.training:
        raise ValueError("speech_eval_only")
    layers = model.get_base_model().model.language_model.layers
    inputs, cache, captured, handles = [], {}, [], []

    def before(module, args, kwargs):
        if inputs or module is not model:
            raise ValueError("duplicate_speech_input")
        ids, mask = kwargs["input_ids"], kwargs["attention_mask"]
        if ids.ndim != 2 or ids.shape != mask.shape or ids.shape[0] != len(rows):
            raise ValueError("unexpected_speech_inputs")
        inputs.append((ids.detach().cpu().tolist(), mask.detach().cpu().tolist()))

    def hook(index):
        def capture(module, args, output):
            if index in cache or module is not layers[index - 1]:
                raise ValueError("duplicate_speech_layer")
            tensor = output[0] if isinstance(output, tuple) else output
            cache[index] = tensor.detach().clone()

        return capture

    def finish(module, args):
        if captured or len(inputs) != 1 or set(cache) != set(LAYERS) or module is not head:
            raise ValueError("incomplete_speech_layers")
        hidden, _, meta = args
        ids, masks = inputs[0]
        if hidden.ndim != 3 or hidden.shape[:2] != (len(rows), len(ids[0])):
            raise ValueError("unexpected_speech_columns")
        positions, cols = head._readout_positions(meta["record_index"], meta, hidden.shape[1], hidden.device)
        bounds = []
        for i, (seq, mask, request) in enumerate(zip(ids, masks, rows, strict=True)):
            active = [j for j, value in enumerate(mask) if value == 1]
            if (
                not active
                or active != list(range(active[0], active[-1] + 1))
                or any(x not in (0, 1) for x in mask)
                or int(cols[i]) not in active
                or int(positions[i]) != i
            ):
                raise ValueError("bad_speech_padding")
            left, right = span(tokenizer, seq[active[0] : active[-1] + 1], request[0]["用户原话"])
            bounds.append((active[0] + left, active[0] + right))
        states = [cache[i] for i in LAYERS] + [hidden.detach()]
        if any(h.shape != hidden.shape for h in states):
            raise ValueError("incompatible_speech_layers")
        captured.append(torch.stack([_views(h, bounds, h[positions, cols, :]) for h in states], dim=1))

    try:
        with speech.observe(head, rows) as last:
            handles.append(model.register_forward_pre_hook(before, with_kwargs=True))
            for index in LAYERS:
                handles.append(layers[index - 1].register_forward_hook(hook(index)))
            handles.append(head.register_forward_pre_hook(finish))
            yield captured
        if len(captured) != 1 or not torch.equal(last[0], captured[0][:, -1, 0]):
            raise ValueError("speech_readout_mismatch")
    finally:
        for handle in handles:
            handle.remove()
        cache.clear()
        inputs.clear()
