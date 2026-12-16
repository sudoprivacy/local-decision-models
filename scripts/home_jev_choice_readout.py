"""Inference-only vocabulary projection for the office Qwen JEV decision service."""

from contextvars import ContextVar
from functools import wraps

purpose_collector = ContextVar("purpose_collector", default=None)


def compact_choice_scores(head, projection, hidden, meta):
    import torch
    from torch.nn import functional as F

    # In the final option softmax the vocabulary log-normalizer is common to all
    # choices. The active head still applies its own slot bias and temperatures.
    ids = head.verbalizer_ids
    weight = projection.weight.index_select(0, ids)
    logits = F.linear(hidden[:, -1:, :], weight)
    slots = torch.arange(ids.numel(), device=ids.device)
    # The serial provider may swap adapters between requests. Read the current
    # IDs and parameters on each call, leaving the checkpoint buffers intact.
    return torch.func.functional_call(head, {"verbalizer_ids": slots}, (hidden, logits, meta))


def enable_choice_readout(model):
    import torch
    from swift.model.decision_head import JevVerbalizerHead, get_scoring_head
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = get_scoring_head(model)
    projection = core.get_output_embeddings()
    if (not isinstance(core, Qwen3_5ForConditionalGeneration) or type(head) is not JevVerbalizerHead
            or type(projection) is not torch.nn.Linear or projection.bias is not None
            or projection.weight.device != head.verbalizer_ids.device):
        raise ValueError("Choice readout requires the colocated Qwen3.5 JEV head and dense output projection")

    original = core.forward

    @wraps(original)
    def decision_forward(*args, **kwargs):
        meta = kwargs.get("decision_meta")
        if (core.training or torch.is_grad_enabled() or kwargs.get("labels") is not None
                or not isinstance(meta, dict) or meta.get("left_padding") is not True):
            return original(*args, **kwargs)
        inputs = dict(kwargs)
        del inputs["decision_meta"]
        inputs.pop("labels", None)
        inputs.pop("logits_to_keep", None)
        inputs["return_dict"] = True
        # The JEV head selects the last position for every left-padded row.
        hidden = core.model(*args, **inputs).last_hidden_state
        collect = purpose_collector.get()
        if collect is not None:
            collect(hidden, inputs.get("input_ids"))
        return compact_choice_scores(head, projection, hidden, meta)

    core.forward = decision_forward
