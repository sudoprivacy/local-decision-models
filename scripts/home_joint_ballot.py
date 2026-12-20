"""Share only the unadapted feed-forward computation of two local 9B votes.

The UnixStreamServer runs one request at a time. Swift builds the two attention
masks and scores the two heads independently. Only one lane executes decoder
code at a time and both use the same CUDA stream. Never use a partially scored
pair or let a worker survive the lifetime of the model modifications.
"""

import threading
import time
from contextlib import contextmanager
from functools import wraps
from queue import Empty, Queue

_exclusive = threading.Lock()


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


def _combine(torch, block, original, adapted, left, right):
    # The pinned Qwen block adds its MLP output exactly once to the residual.
    # Keep the original two attention paths, including their separate adapters.
    features = []

    def capture(hidden):
        features.append(hidden)
        return torch.zeros_like(hidden)

    with _forward(block.mlp, capture):
        saved = [module._active_adapter for module in adapted]
        try:
            for module in adapted:
                if module.active_adapters != ["default"]:
                    raise RuntimeError("unexpected adapter")
                module._active_adapter = ["member"]
            a = original(left[0], **left[1])
        finally:
            for module, active in zip(adapted, saved, strict=True):
                module._active_adapter = active
        b = original(right[0], **right[1])
    if len(features) != 2 or not torch.is_tensor(a) or not torch.is_tensor(b):
        raise RuntimeError("unexpected residual layout")
    if any(x.ndim != 3 or x.shape != y.shape for x, y in zip(features, (a, b), strict=True)):
        raise RuntimeError("unexpected feed-forward layout")
    flat = [x.flatten(0, 1) for x in features]
    x, y = block.mlp(torch.cat(flat).unsqueeze(0)).split([v.size(0) for v in flat], 1)
    return a + x.view_as(a), b + y.view_as(b)


def _interleave(torch, blocks, roles, left, right, *, timeout):
    """The calling thread owns the member head. Release it only after restoring that head."""
    from contextlib import ExitStack

    submit, ready = Queue(), Queue()
    owner = threading.current_thread()
    stream = torch.cuda.current_stream()
    stopped = threading.Event()
    result = []
    errors = []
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
            a, b = _combine(torch, block, original, roles[index], (hidden, params), (x, kw))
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
        return first, result[0]


def score_pair(engine, adapters, member_rows, direction_rows, score):
    import torch

    if len(member_rows) != 2 or len(direction_rows) not in (1, 3):
        raise ValueError("expected one named lamp ballot")
    if not _exclusive.acquire(blocking=False):
        raise RuntimeError("concurrent joint scoring")
    try:
        start = time.perf_counter()
        model = engine.model
        blocks = tuple(model.get_base_model().model.language_model.layers)
        if (model.training or len(blocks) != 32 or adapters.model is not model or adapters.active != "member"
                or model.active_adapters != ["member"] or engine.template.truncation_strategy != "raise"):
            raise RuntimeError("incompatible model or template")
        roles = []
        for block in blocks:
            adapted = [m for m in block.modules() if hasattr(m, "lora_A")]
            if (not adapted or any("member" not in m.lora_A or "default" not in m.lora_A for m in adapted)
                    or any(hasattr(m, "lora_A") for m in block.mlp.modules())):
                raise RuntimeError("incompatible layer adapters")
            roles.append(adapted)

        def direction():
            try:
                adapters.select("default")
                return score(engine, direction_rows)[0]
            finally:
                adapters.select("member")

        first, second = _interleave(torch, blocks, roles, lambda: score(engine, member_rows)[0],
                                    direction, timeout=6)
        if (adapters.active != "member" or model.active_adapters != ["member"]
                or len(first) != len(member_rows) or len(second) != len(direction_rows)):
            raise RuntimeError("invalid joint readout")
        return first, second, (time.perf_counter() - start) * 1000
    finally:
        _exclusive.release()
