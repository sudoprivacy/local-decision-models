"""Project only the trained choice columns while retaining every joint decision position."""

from functools import wraps


def joint_choice_scores(head, projection, hidden, meta):
    import torch
    from torch.nn import functional as F

    # JointHead reads several positions per row. Keep that axis intact for
    # position validation, the feature hook and per-question calibration.
    # The vocabulary normalizer cancels in the softmax over options.
    ids = head.verbalizer_ids
    weight = projection.weight.index_select(0, ids)
    logits = F.linear(hidden, weight)
    slots = torch.arange(ids.numel(), device=ids.device)
    return torch.func.functional_call(head, {"verbalizer_ids": slots}, (hidden, logits, meta))


def select_joint_head(heads, active, meta):
    """Do not allow a review template to use another role's scoring head."""
    if len(active) != 1:
        raise ValueError("Expected exactly one active adapter")
    selected = heads.get(active[0])
    joint = isinstance(meta, dict) and "readout_positions" in meta
    if (selected is not None) != joint:
        raise ValueError("Mismatched decision template and active adapter")
    return selected


def enable_joint_choice_readout(model, *, review_head=None, review_role=None, additional_heads=None):
    import torch
    from home_joint_swift_plugin import JointHead
    from swift.model.decision_head import get_scoring_head
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    if (review_head is None) != (review_role is None):
        raise ValueError("Select a review role and its own trained head together")
    head = get_scoring_head(model) if review_head is None else review_head
    projection = core.get_output_embeddings()
    if (not isinstance(core, Qwen3_5ForConditionalGeneration) or type(head) is not JointHead
            or type(projection) is not torch.nn.Linear or projection.bias is not None
            or projection.weight.device != head.verbalizer_ids.device):
        raise ValueError("Expected the colocated Qwen3.5 joint lamp head and a dense output projection")
    heads = {} if review_role is None else {review_role: head}
    for name, other in (additional_heads or {}).items():
        if (not heads or name in heads or not isinstance(name, str) or not name
                or type(other) is not JointHead or projection.weight.device != other.verbalizer_ids.device):
            raise ValueError("Unexpected additional lamp role")
        heads[name] = other
    original = core.forward

    @wraps(original)
    def forward(*args, **kwargs):
        meta = kwargs.get("decision_meta")
        selected = head
        if review_role is not None:
            selected = select_joint_head(heads, model.active_adapters, meta)
            if selected is None:
                return original(*args, **kwargs)
        if (core.training or torch.is_grad_enabled() or kwargs.get("labels") is not None
                or not isinstance(meta, dict) or "readout_positions" not in meta
                or kwargs.get("logits_to_keep") is not None):
            if review_role is not None:
                raise ValueError("Shared reviewer needs a complete inference-only input")
            return original(*args, **kwargs)
        inputs = dict(kwargs)
        del inputs["decision_meta"]
        inputs.pop("labels", None)
        inputs.pop("logits_to_keep", None)
        inputs["return_dict"] = True
        hidden = core.model(*args, **inputs).last_hidden_state
        return joint_choice_scores(selected, projection, hidden, meta)

    core.forward = forward
