"""Lab-only extraction of two option orders in an existing turn-on review."""
import json


def boundaries(tokenizer, ids, state):
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    serialized = json.dumps(state, ensure_ascii=False)
    if text.count(serialized) != 1:
        raise ValueError("Missing unique lamp confirmation state")
    start = text.index(serialized)
    at = start + len(serialized) - 1
    raw = json.dumps(state["员工原话"], ensure_ascii=False)
    left = start + len('{"员工原话": "')
    right = left + len(raw) - 2
    if not serialized.startswith('{"员工原话": ' + raw + ', ') or right <= left:
        raise ValueError("Missing initial employee turn")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    bounds = encoded["offset_mapping"]
    if encoded["input_ids"] != ids or len(bounds) != len(ids):
        raise ValueError("Retokenization mismatch")
    content = [i for i, (a, b) in enumerate(bounds) if a < right and b > left]
    end = [i for i, (a, b) in enumerate(bounds) if a <= at < b]
    if not end or not content or content[-1] >= end[-1]:
        raise ValueError("Invalid state token spans")
    return content[0], content[-1] + 1, end[-1]


def read_layers(scorer, first, second, run, indices=(16, 24)):
    """Consume the original pair, capturing features independent of the expected answer."""
    import numpy as np
    import torch
    from home_jev_choice_readout import purpose_collector

    state, question, options = first
    if (second[:2] != (state, question) or list(options.items()) != list(reversed(second[2].items()))
            or set(options) != {"power", "other"} or not state["选中灯具"] or state["设备当前电源"] != "关"):
        raise ValueError("Invalid paired lamp questions")
    layers = scorer.engine.model.get_base_model().model.language_model.layers
    if (purpose_collector.get() is not None or len(indices) != 2 or len(set(indices)) != len(indices)
            or not all(0 < i < len(layers) for i in indices)):
        raise ValueError("Invalid layer capture")
    buffer, handles, rows = {}, [], []

    def callback(index):
        def save(module, args, output):
            if index in buffer:
                raise ValueError("Repeated layer")
            h = output[0] if isinstance(output, tuple) else output
            buffer[index] = h.detach().clone()
        return save

    def finish(hidden, input_ids=None):
        if input_ids.shape != hidden.shape[:2] or set(buffer) != set(indices):
            raise ValueError("Incomplete layer capture")
        stacked = [buffer[i] for i in indices] + [hidden]
        if any(h.shape != hidden.shape for h in stacked):
            raise ValueError("Inconsistent shapes")
        for r, ids in enumerate(input_ids.detach().cpu().tolist()):
            left, right, end = boundaries(scorer.utterance_tokenizer, ids, state)
            features = []
            for h in stacked:
                raw = torch.nn.functional.normalize(h[r, left:right].float(), dim=-1).mean(dim=0)
                features.append(torch.stack((h[r, -1].float(), h[r, end].float(), raw)))
            rows.append(torch.stack(features).detach().cpu().numpy().copy())
        buffer.clear()

    token = purpose_collector.set(finish)
    try:
        for i in indices:
            handles.append(layers[i - 1].register_forward_hook(callback(i)))
        votes, elapsed = run(first, second)
        answers = tuple(votes)
    finally:
        purpose_collector.reset(token)
        for handle in handles:
            handle.remove()
    x = np.asarray(rows)
    if (len(answers) != 2 or not set(answers) <= set(options)
            or x.shape != (2, 3, 3, 4096) or not np.isfinite(x).all()):
        raise ValueError("Invalid confirmation capture")
    return x, answers, elapsed
