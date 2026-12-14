"""Trace model calls and field parsing in an isolated copy of the employee scene-catalog path."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch


@contextmanager
def track(scorer, text, module):
    counts = Counter()

    def record_parser(name):
        original = getattr(module, name)

        @wraps(original)
        def traced(raw, *args, **kwargs):
            if raw != text:
                raise ValueError("Unexpected parser input")
            counts[name + "_calls"] += 1
            result = original(raw, *args, **kwargs)
            counts[name + "_matches"] += result is not None
            return result

        return traced

    def seen_raw(state):
        if isinstance(state, dict):
            return any(seen_raw(value) for value in state.values())
        if isinstance(state, (list, tuple)):
            return any(seen_raw(value) for value in state)
        return state == text

    def scoring(name):
        original = getattr(scorer, name)

        @wraps(original)
        def traced(*args, **kwargs):
            counts[name + "_calls"] += 1
            if name == "option_votes":
                states = [spec[0] for spec in args[0]]
            else:
                states = [args[0]]
            counts["raw_in_state"] += sum(seen_raw(state) for state in states)
            return original(*args, **kwargs)

        return traced

    with ExitStack() as stack:
        for name in ("lamp_setting", "named_lamp_power_observation", "contact_observation"):
            stack.enter_context(patch.object(module, name, record_parser(name)))
        for name in ("choose", "option_votes"):
            stack.enter_context(patch.object(scorer, name, scoring(name)))
        yield counts
