"""Use frozen room and member readouts to check the two orders of an authorized lamp inventory."""

from time import perf_counter

from group_power_verifier import group_inventory, group_power_advice
from joint_lamp_decision import ballot, decision, model_request
from prepare_power_polarity import INTENTS, SYMBOLS, direction


def checked_plan(polarity, members):
    if polarity == "hold" or not members or direction(members) != polarity:
        return None
    return members


def projected_plans(features, members, weights):
    """Read one room and each named lamp from the same actual model forward."""
    import torch

    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("Expected one room position followed by all lamp positions")
    room = (features[0] @ weights["room_weight"] + weights["room_bias"]).detach().cpu()
    lamps = features[1:] @ weights["lamp_weight"] + weights["lamp_bias"]
    if "lamp_mean_weight" in weights:
        relative = weights["lamp_mean_weight"]
        if relative.shape != weights["lamp_weight"].shape:
            raise ValueError("Invalid relative lamp projection")
        lamps = lamps + features[1:].mean(dim=0) @ relative
    lamps = lamps.detach().cpu()
    if (
        room.shape != (len(INTENTS),)
        or lamps.shape != (features.shape[0] - 1, len(SYMBOLS))
        or not torch.isfinite(room).all()
        or not torch.isfinite(lamps).all()
    ):
        raise ValueError("Invalid room or lamp scores")
    if members is not None and len(members) != len(lamps):
        raise ValueError("Different inventory sizes in the same model answer")
    idx = room.argmax().item()
    intent = INTENTS[idx] if (room == room[idx]).sum().item() == 1 else "hold"
    projected = None
    if (lamps == lamps.amax(dim=1, keepdim=True)).sum(dim=1).eq(1).all():
        projected = "".join(SYMBOLS[j] for j in lamps.argmax(dim=1).tolist())
    return intent, checked_plan(intent, members), checked_plan(intent, projected)


def score_polarity_group(engine, head, weights, observation, text, *, context=None):
    """Capture both row orders in one call on a serialized offline decision engine."""
    import torch
    from swift.infer_engine import RequestConfig

    labels, names = group_inventory(observation)
    orders = [names, names[::-1]]
    captured = []
    batches_seen = []

    def observe(module, args):
        states, _, meta = args
        record = meta["record_index"]
        batches = states.shape[0]
        if len(captured) + batches > len(orders):
            raise ValueError("Unexpected rows during group scoring")
        rows, cols = module._readout_positions(record, meta, states.shape[1], states.device)
        for idx in range(batches):
            positions = cols[rows == idx]
            if len(positions) != 1 + len(names):
                raise ValueError("Missing lamp or room position")
            captured.append(states[idx, positions].detach().float())
        batches_seen.append(batches)

    ballots = [ballot(text, order) for order in orders]
    if context is not None:
        ballots = [context(row, order, "state") for row, order in zip(ballots, orders, strict=True)]
    requests = [model_request(row) for row in ballots]
    torch.cuda.synchronize()
    start = perf_counter()
    handle = head.register_forward_pre_hook(observe)
    try:
        answers = engine.infer(requests, RequestConfig(stream=False), use_tqdm=False)
    finally:
        handle.remove()
    plans = {"checked": [], "fitted": []}
    for answer, order, features in zip(answers, orders, captured, strict=True):
        if isinstance(answer, Exception):
            raise answer
        _, members, _ = decision(answer.choices[0].message.content, order)
        _, checked, fitted = projected_plans(features, members, weights)
        plans["checked"].append(checked)
        plans["fitted"].append(fitted)
    torch.cuda.synchronize()
    ms = round((perf_counter() - start) * 1000)
    return {
        arm: group_power_advice(observation["observed_at"], labels, *pair, ms)
        for arm, pair in plans.items()
    }, batches_seen
