"""Collect intermediate and final Qwen text representations in a lab-only pass."""


def collect_layers(scorer, raw, indices=(8, 16, 24)):
    import numpy as np
    from home_decision_provider import TiedDecision
    from home_jev_choice_readout import purpose_collector
    from home_room_request_purpose import purpose_question
    from home_utterance_pool import pool, span

    model = scorer.engine.model.get_base_model().model
    layers = model.language_model.layers
    if purpose_collector.get() is not None or len(set(indices)) != len(indices):
        raise ValueError("Expected a fresh collection")
    if not indices or not all(0 < i < len(layers) for i in indices):
        raise ValueError("Invalid layer")
    buffer, handles, pooled = {}, [], []

    def callback(index):
        def save(module, args, output):
            if index in buffer:
                raise ValueError("Unexpected repeated layer")
            h = output[0] if isinstance(output, tuple) else output
            buffer[index] = h.detach().clone()
        return save

    def finish(hidden, input_ids=None):
        if pooled or input_ids.shape != hidden.shape[:2] or set(buffer) != set(indices):
            raise ValueError("Incomplete layer capture")
        bounds = span(scorer.utterance_tokenizer, input_ids[0].detach().cpu().tolist(), raw)
        for h in [buffer[i] for i in indices] + [hidden]:
            if h.shape != hidden.shape:
                raise ValueError("Layer mismatch")
            pooled.append(pool(h, bounds)[:3])

    token = purpose_collector.set(finish)
    try:
        for index in indices:
            handles.append(layers[index - 1].register_forward_hook(callback(index)))
        state, prompt, opts = purpose_question(raw)
        try:
            purpose, cost = scorer.choose(state, {"question": prompt, "options": list(opts.values())},
                                          list(opts), require_full_input=True, purpose=True)
        except TiedDecision as dispute:
            purpose, cost = "tie", dispute.elapsed_ms
    finally:
        for handle in handles:
            handle.remove()
        purpose_collector.reset(token)
    values = np.asarray(pooled)
    if values.shape != (len(indices) + 1, 3, 4096) or not np.isfinite(values).all():
        raise ValueError("Invalid feature capture")
    return values, purpose, cost
