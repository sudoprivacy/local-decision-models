"""Share unadapted feed-forward work and optional dense input projections of two 9B votes.

The UnixStreamServer runs one request at a time. Swift builds the two attention
masks and scores the two heads independently. Only one lane executes decoder
code at a time and both use the same CUDA stream. Never use a partially scored
pair or let a worker survive the lifetime of the model modifications.
"""

import hashlib
import json
import threading
import time
import weakref
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from queue import Empty, Queue

_exclusive = threading.Lock()


def _purpose_key(text, state, question, options):
    # Option order is part of the forward pass. Do not keep the utterance in the slot.
    encoded = json.dumps([text, state, question, list(options.items())], ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode()).digest()


class PurposeBallot:
    """One text-only forward for the next authenticated post of this exact turn.

    Never carry over the room, history, target, decision, or any write authority.
    The normal room scorer must ask for this precise question before using it.
    """

    def __init__(self, turn):
        self.turn = turn
        self.deadline = 0
        self.prepared = None

    def run(self, scorer, rows, score):
        from home_lamp_layer_review import capture_review
        from home_lamp_object_guard import capture_lamp_object
        from home_power_veto import capture_one
        from home_room_request_purpose import purpose_question

        start = time.monotonic()
        if len(rows) != 1 or self.prepared is not None or scorer.room_adapters.active != "scene_intent":
            raise RuntimeError("expected one initial scene ballot")
        text = rows[0][0]["用户原话"]
        state, q, opts = purpose_question(text)
        specs = [(state, {"question": q, "options": list(opts.values())})]
        features, layers, mentions = [], [], []
        model, tokenizer = scorer.engine.model, scorer.utterance_tokenizer
        try:
            scorer.room_adapters.select("purpose")
            with ExitStack() as stack:
                stack.enter_context(capture_one(features, text, tokenizer))
                stack.enter_context(capture_review(model, layers, features, text, tokenizer, paired=True))
                stack.enter_context(capture_lamp_object(text, tokenizer, mentions))
                choice, scenes, _ = _score_roles(scorer.engine, scorer.room_adapters, specs, rows, score,
                                                  ("purpose", "scene_intent"))
        finally:
            scorer.room_adapters.select("scene_intent")
        if len(features) != 1 or len(layers) != 3 or len(mentions) != 1 or mentions[0][0] != text:
            raise RuntimeError("incomplete purpose attribution")
        self.prepared = (weakref.ref(model), _purpose_key(text, state, q, opts), features, layers,
                         mentions[0][1:], choice[0])
        self.deadline = time.monotonic() + 2
        return scenes, (time.monotonic() - start) * 1000

    def consume(self, scorer, text, spec, features, review, mentions):
        from home_target_score import option_probabilities

        pending, self.prepared = self.prepared, None
        if pending is None or time.monotonic() >= self.deadline or review is None:
            return None
        model, key, captured, layers, mention, response = pending
        if (scorer.engine is None or model() is not scorer.engine.model or key != _purpose_key(text, *spec)
                or features or review.layers or mentions):
            return None
        scorer.room_adapters.select("purpose")
        features.extend(captured)
        review.layers.extend(layers)
        mentions.append((text, *mention))
        # Keep ties and validation at the original decision point. The scene paid for the forward.
        return scorer.winning_action(option_probabilities(response), list(spec[2]), 0), 0


class NamedBallot:
    """One optional second score, scoped to this invocation of the named selector."""

    def __init__(self, text, opening):
        from home_room_brightness import power_on_questions
        from home_room_selection import lamp_direction_question

        self.specs = (lamp_direction_question(text),)
        if opening:
            self.specs += tuple(power_on_questions(text))
        self.responses = None

    def run(self, scorer, rows, score):
        if len(rows) != 2:
            return score(scorer.engine, rows)
        if self.responses is not None:
            raise RuntimeError("duplicate scope vote")
        other = [(state, {"question": q, "options": list(options.values())})
                 for state, q, options in self.specs]
        first, self.responses, cost = score_pair(scorer.engine, scorer.room_adapters, rows, other, score)
        return first, cost

    def consume(self, scorer, specs):
        from home_target_score import option_probabilities

        responses, self.responses = self.responses, None
        if responses is None:
            return None
        if (len(specs) != len(self.specs) or
                any((a, q, tuple(opts.items())) != (b, r, tuple(other.items()))
                    for (a, q, opts), (b, r, other) in zip(specs, self.specs, strict=True))):
            raise ValueError("direction ballot changed")
        scorer.room_adapters.select("default")
        return (option_probabilities(r) for r in responses), 0


@contextmanager
def _forward(module, replacement):
    if "forward" in vars(module):
        raise RuntimeError("layer already overridden")
    module.forward = replacement
    try:
        yield
    finally:
        del module.forward


def enable_gdn_inputs(adapters):
    """Check the exact decoder that normalizes and masks both projection inputs."""
    import torch
    from compare_room_prefix import _SOURCE
    from transformers.models.qwen3_5 import modeling_qwen3_5 as module

    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != _SOURCE:
        raise ValueError("Unverified Qwen3.5 input projection path")
    blocks = adapters.model.get_base_model().model.language_model.layers
    linear = [b for b in blocks if hasattr(b, "linear_attn")]
    if len(blocks) != 32 or len(linear) != 24:
        raise ValueError("Unexpected GDN layer layout")
    for block in linear:
        if (type(block) is not module.Qwen3_5DecoderLayer
                or type(block.linear_attn) is not module.Qwen3_5GatedDeltaNet):
            raise ValueError("Unexpected GDN implementation")
        _gdn_bases(torch, block.linear_attn)
    adapters.gdn_mask = module.apply_mask_to_padding_states


def _gdn_bases(torch, attention):
    # Keep PEFT wrappers live on both paths. The dense weight under the
    # wrapper is shared, but each lane must still run its own LoRA update.
    bases = []
    for projection in (attention.in_proj_qkv, attention.in_proj_z):
        base = projection.get_base_layer() if hasattr(projection, "get_base_layer") else projection
        if (type(base) is not torch.nn.Linear or base.training or "forward" in vars(base)
                or base._forward_hooks or base._forward_pre_hooks):
            raise RuntimeError("Expected an unmodified dense GDN base")
        bases.append(base)
    return bases


@contextmanager
def _gdn_inputs(torch, block, left, right, mask, checks):
    if mask is None or not hasattr(block, "linear_attn"):
        yield
        return
    norm = block.input_layernorm
    bases = _gdn_bases(torch, block.linear_attn)
    lanes = (left, right)
    raw = [lane[0] for lane in lanes]
    normalized = [norm(x) for x in raw]
    inputs = [mask(x, lane[1].get("attention_mask")) for x, lane in zip(normalized, lanes, strict=True)]
    flat = [x.flatten(0, 1) for x in inputs]
    joined = torch.cat(flat)
    pending = []
    seen = [None, None]

    def consume(expected, outputs):
        calls = list(enumerate(zip(expected, outputs, strict=True)))
        pending.append(calls)

        def forward(x):
            if not calls:
                raise RuntimeError("Duplicate GDN input")
            index, (ref, out) = calls.pop(0)
            if x.shape != ref.shape or x.dtype != ref.dtype or x.device != ref.device:
                raise RuntimeError("Invalid GDN input layout")
            last = seen[index]
            if x is not ref and not (last is not None and x is last[0] and ref is last[1]):
                # Verify masked copies on-device. Check the combined result
                # once per pair rather than synchronizing after every layer.
                checks.append(torch.eq(x, ref).all())
                seen[index] = x, ref
            return out
        return forward

    with ExitStack() as stack:
        stack.enter_context(_forward(norm, consume(raw, normalized)))
        for base in bases:
            pair = base(joined).split([x.size(0) for x in flat], 0)
            outputs = [y.view(*x.shape[:2], -1) for x, y in zip(inputs, pair, strict=True)]
            stack.enter_context(_forward(base, consume(inputs, outputs)))
        yield
        if any(pending):
            raise RuntimeError("Incomplete GDN projections")


def _verify_inputs(torch, checks):
    if checks and not torch.stack(checks).all().item():
        raise RuntimeError("GDN input changed during paired scoring")


def _combine(torch, block, original, adapted, left, right, roles, *, gdn_mask=None, checks=None):
    # The pinned Qwen block adds its MLP output exactly once to the residual.
    # Keep the original two attention paths, including their separate adapters.
    features = []

    def capture(hidden):
        features.append(hidden)
        return torch.zeros_like(hidden)

    with _gdn_inputs(torch, block, left, right, gdn_mask, checks), _forward(block.mlp, capture):
        if any(module.active_adapters != [roles[0]] for module in adapted):
            raise RuntimeError("unexpected adapter")
        a = original(left[0], **left[1])
        saved = [module._active_adapter for module in adapted]
        try:
            for module in adapted:
                module._active_adapter = [roles[1]]
            b = original(right[0], **right[1])
        finally:
            for module, active in zip(adapted, saved, strict=True):
                module._active_adapter = active
    if len(features) != 2 or not torch.is_tensor(a) or not torch.is_tensor(b):
        raise RuntimeError("unexpected residual layout")
    if any(x.ndim != 3 or x.shape != y.shape for x, y in zip(features, (a, b), strict=True)):
        raise RuntimeError("unexpected feed-forward layout")
    flat = [x.flatten(0, 1) for x in features]
    x, y = block.mlp(torch.cat(flat).unsqueeze(0)).split([v.size(0) for v in flat], 1)
    return a + x.view_as(a), b + y.view_as(b)


def _interleave(torch, blocks, roles, left, right, *, timeout, names=("member", "default"), gdn_mask=None):
    """The calling thread owns the first head. Release it only after restoring that head."""
    submit, ready = Queue(), Queue()
    owner = threading.current_thread()
    stream = torch.cuda.current_stream()
    stopped = threading.Event()
    result = []
    errors = []
    checks = []
    completed = 0

    def wait(channel):
        try:
            item = channel.get(timeout=timeout)
        except Empty:
            raise TimeoutError("joint scoring rendezvous expired") from None
        if item is None or stopped.is_set():
            if errors:
                raise RuntimeError("direction scoring failed") from errors[0]
            raise RuntimeError("joint scoring interrupted")
        return item

    def work():
        try:
            with torch.cuda.stream(stream):
                result.append(right())
        except BaseException as exc:
            errors.append(exc)
        finally:
            ready.put(None)

    worker = threading.Thread(target=work, name="lamp-direction")

    def layer(index, block):
        original = block.forward

        @wraps(original)
        def run(x, **kw):
            nonlocal completed
            if torch.is_grad_enabled() or torch.cuda.current_stream() != stream or stopped.is_set():
                raise RuntimeError("expected inference on the request stream")
            if threading.current_thread() is owner:
                if completed != index:
                    raise RuntimeError("unexpected member layer")
                submit.put((index, x, kw))
                if index == 0:
                    worker.start()
                hidden = wait(ready)
                if index + 1 == len(blocks):
                    worker.join(timeout)
                    if worker.is_alive():
                        raise TimeoutError("direction scoring did not finish")
                    if errors or len(result) != 1:
                        raise RuntimeError("missing direction readout")
                return hidden
            if threading.current_thread() is not worker:
                raise RuntimeError("foreign model call")
            expected, hidden, params = wait(submit)
            if index != expected or index != completed:
                raise RuntimeError("mismatched layer order")
            a, b = _combine(torch, block, original, roles[index], (hidden, params), (x, kw), names,
                            gdn_mask=gdn_mask, checks=checks)
            completed += 1
            ready.put(a)
            return b

        return run

    with ExitStack() as stack:
        for index, block in enumerate(blocks):
            stack.enter_context(_forward(block, layer(index, block)))
        try:
            first = left()
        finally:
            stopped.set()
            submit.put(None)
            # Do not restore shared modules while the other lane is in flight.
            if worker.ident is not None:
                worker.join()
        if errors or completed != len(blocks) or len(result) != 1:
            raise RuntimeError("incomplete joint scoring")
        _verify_inputs(torch, checks)
        return first, result[0]


def score_pair(engine, adapters, member_rows, direction_rows, score):
    if len(member_rows) != 2 or len(direction_rows) not in (1, 3):
        raise ValueError("expected one named lamp ballot")
    return _score_roles(engine, adapters, member_rows, direction_rows, score, ("member", "default"))


@contextmanager
def _second_readout(torch, adapters, first, second):
    """The first lane is parked inside the decoder until the worker restores its head."""
    # Swift keeps the original head in a closure. Copy every parameter and
    # calibration buffer in place, just as RoomAdapters.select does. No need
    # to walk PEFT twice since _combine already switches every adapted layer.
    destinations = adapters.destinations
    if (not destinations or adapters.active != first
            or any(adapters.values[name].keys() != destinations.keys() for name in (first, second))):
        raise RuntimeError("incomplete joint scoring head")

    def load(name):
        with torch.no_grad():
            for key, tensor in destinations.items():
                tensor.copy_(adapters.values[name][key])

    try:
        load(second)
        yield
    finally:
        try:
            load(first)
        except BaseException:
            # A subsequent select must reload the head even for the same role.
            adapters.active = None
            raise


def _score_roles(engine, adapters, first_rows, other_rows, score, names):
    import torch

    first_role, second_role = names
    if not _exclusive.acquire(blocking=False):
        raise RuntimeError("concurrent joint scoring")
    try:
        start = time.perf_counter()
        model = engine.model
        blocks = tuple(model.get_base_model().model.language_model.layers)
        if (model.training or len(blocks) != 32 or adapters.model is not model or adapters.active != first_role
                or model.active_adapters != [first_role] or engine.template.truncation_strategy != "raise"):
            raise RuntimeError("incompatible model or template")
        roles = []
        for block in blocks:
            adapted = [m for m in block.modules() if hasattr(m, "lora_A")]
            if (not adapted or any(first_role not in m.lora_A or second_role not in m.lora_A for m in adapted)
                    or any(hasattr(m, "lora_A") for m in block.mlp.modules())):
                raise RuntimeError("incompatible layer adapters")
            roles.append(adapted)
        if ({id(m) for m in model.modules() if hasattr(m, "lora_A")}
                != {id(m) for row in roles for m in row}):
            raise RuntimeError("adapter outside paired decoder blocks")

        def direction():
            with _second_readout(torch, adapters, first_role, second_role):
                return score(engine, other_rows)[0]

        first, second = _interleave(torch, blocks, roles, lambda: score(engine, first_rows)[0],
                                    direction, timeout=6, names=names, gdn_mask=getattr(adapters, "gdn_mask", None))
        if (adapters.active != first_role or model.active_adapters != [first_role]
                or len(first) != len(first_rows) or len(second) != len(other_rows)):
            raise RuntimeError("invalid joint readout")
        return first, second, (time.perf_counter() - start) * 1000
    finally:
        _exclusive.release()
