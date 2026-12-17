"""One-shot Qwen3.5 prefix reuse for a pair of text-only scoring calls.

The first score still uses the full, untouched token sequence. Keep the full
attention KV, convolution inputs and recurrent states at one common boundary.
A second score can use it exactly once after comparison of actual tensor inputs.
Nothing is stored across turns. Requires a serial inference engine.
"""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial
from hashlib import sha256
from pathlib import Path

from torch import equal, is_grad_enabled, is_tensor

_ACTIVE = ContextVar("office_gdn_prefix", default=None)
_SOURCE = "641da34484f6b9769e28615c680cc4e3202afbf5bdbf1da7d56d5a3d678918c7"


def cut_for(n, *, lamp_probe=False):
    # The two room prompts can differ in their last 230 tokens. Keep the
    # previous boundary except when those suffix tokens may cross it.
    reserve = 232 if lamp_probe else 224
    return ((n - reserve) // 64) * 64 if 640 <= n <= 2048 else 0


def eligible(args, inputs):
    if args or is_grad_enabled():
        return False
    ids = inputs.get("input_ids")
    if not is_tensor(ids) or ids.ndim != 2 or ids.shape[0] != 1:
        return False
    if any(k not in {"input_ids", "attention_mask", "position_ids", "return_dict", "use_cache"}
           and v is not None for k, v in inputs.items()):
        return False
    mask = inputs.get("attention_mask")
    if mask is not None and (mask.shape != ids.shape or not bool((mask == 1).all())):
        return False
    pos = inputs.get("position_ids")
    return pos is None or (is_tensor(pos) and pos.shape[-1] == ids.shape[-1] and pos.ndim in (2, 3))


def same_prefix(prefix, inputs, cut):
    if inputs["input_ids"].shape[-1] < cut + 2:
        return False
    for k in ("input_ids", "position_ids", "attention_mask"):
        a, b = prefix[k], inputs.get(k)
        if a is None and b is None:
            continue
        if a is None or b is None or a.dtype != b.dtype or a.device != b.device or not equal(a, b[..., :cut]):
            return False
    return True


class PrefixPair:
    def __init__(self, model, *, lamp_probe=False):
        self.model = model
        self.lamp_probe = lamp_probe
        self.changed_boundary = False
        self.review_power = None
        self.phase = "first"
        self.cut = 0
        self.reused = 0
        self.conv, self.recurrent = {}, {}
        self.inputs = {}
        self.cache = None
        self.adapter = None
        self.shapes = []

    def clear(self):
        self.cache = None
        self.inputs.clear()
        self.conv.clear()
        self.recurrent.clear()
        self.phase = "spent"

    def save_conv(self, index, width, module, args, out):
        if _ACTIVE.get() is self and self.phase == "first":
            if index in self.conv or out.ndim != 3 or out.shape[1] < self.cut:
                raise ValueError("Unexpected QKV projection")
            self.conv[index] = out[:, self.cut - width:self.cut, :].transpose(1, 2).contiguous()

    def save_recurrent(self, index, length, value):
        if self.phase == "first" and self.cut == length:
            if index not in self.conv or index in self.recurrent:
                raise ValueError("Unpaired recurrent cache layer")
            self.recurrent[index] = value

    def trim(self, cache):
        if not self.conv or self.conv.keys() != self.recurrent.keys():
            raise ValueError("Incomplete GDN state")
        for i, layer in enumerate(cache.layers):
            if i in self.conv:
                if (layer.conv_states.shape != self.conv[i].shape
                        or layer.recurrent_states.shape != self.recurrent[i].shape):
                    raise ValueError("Wrong GDN state shape")
                layer.conv_states = self.conv[i]
                # The office prefill accumulates in FP32. Storing this in the default
                # BF16 convolution dtype would lose information on the second pass.
                layer.recurrent_states = self.recurrent[i]
            else:
                layer.crop(self.cut)
                if layer.get_seq_length() != self.cut:
                    raise ValueError("KV crop did not retain the requested prefix")
        if cache.get_seq_length() != self.cut:
            raise ValueError("Inconsistent prefix size")
        self.conv.clear()
        self.recurrent.clear()
        self.cache = cache

    def apply(self, original, *args, **inputs):
        ids = inputs.get("input_ids")
        self.shapes.append((sorted(inputs), list(ids.shape) if is_tensor(ids) else None))
        if self.phase == "spent" or self.model.training or not eligible(args, inputs):
            self.clear()
            return original(*args, **inputs)
        adapter = tuple(self.model.active_adapters)
        if self.phase == "first":
            self.cut = cut_for(ids.shape[-1], lamp_probe=self.lamp_probe)
            self.changed_boundary = self.cut != cut_for(ids.shape[-1])
            if not self.cut or len(adapter) != 1:
                self.clear()
                return original(*args, **inputs)
            self.adapter = adapter
            for k in ("input_ids", "position_ids", "attention_mask"):
                x = inputs.get(k)
                self.inputs[k] = None if x is None else x[..., :self.cut].clone()
        elif ((self.changed_boundary and type(self.review_power) is not bool)
              or self.adapter != adapter or not same_prefix(self.inputs, inputs, self.cut)):
            self.clear()
            return original(*args, **inputs)
        else:
            for k in ("input_ids", "position_ids"):
                if inputs.get(k) is not None:
                    inputs[k] = inputs[k][..., self.cut:]
            inputs["past_key_values"] = self.cache
        token = _ACTIVE.set(self)
        try:
            inputs["use_cache"] = True
            result = original(*args, **inputs)
            if self.phase == "first":
                self.trim(result.past_key_values)
                self.phase = "second"
            else:
                self.reused = self.cut
                self.clear()
            return result
        except Exception:
            self.clear()
            raise
        finally:
            _ACTIVE.reset(token)


@contextmanager
def pinned_prefix_pair(model, *, lamp_probe=False):
    from home_prefill_graph import _graph_prefill
    from transformers.models.qwen3_5 import modeling_qwen3_5 as module
    if sha256(Path(module.__file__).read_bytes()).hexdigest() != _SOURCE:
        raise ValueError("Unverified Qwen3.5 cache format")
    target = model.get_base_model().model
    if type(target) is not module.Qwen3_5Model or _ACTIVE.get() is not None:
        raise ValueError("Expected the pinned serial Qwen model")
    pair = PrefixPair(model, lamp_probe=lamp_probe)
    original = target.forward
    previous = vars(target).get("forward")
    with ExitStack() as stack:
        for layer in target.modules():
            if type(layer) is not module.Qwen3_5GatedDeltaNet:
                continue
            rule = layer.chunk_gated_delta_rule
            if not isinstance(rule, partial) or rule.func is not _graph_prefill:
                raise ValueError("Prefix reuse requires the verified GB10 prefill")
            hook = partial(pair.save_conv, layer.layer_idx, layer.conv_kernel_size)
            stack.callback(layer.in_proj_qkv.register_forward_hook(hook).remove)
            stack.callback(setattr, layer, "chunk_gated_delta_rule", rule)
            layer.chunk_gated_delta_rule = partial(rule, prefix_layer=layer.layer_idx)
        try:
            target.forward = partial(pair.apply, original)
            yield pair
        finally:
            if previous is None:
                del target.forward
            else:
                target.forward = previous
            pair.clear()
