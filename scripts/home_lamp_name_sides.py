"""Offline comparison of prefixes and suffixes around a single known lamp name."""

from home_lamp_name_context import context, name_bounds


def representations(raw, name, ranges, states):
    """Keep the original three views when no independent prefix is available."""
    import numpy as np

    original = context(raw, name, ranges, states)
    if original is None:
        return None
    first, _ = name_bounds(raw, name, ranges)
    if first == 0:
        return original, original.copy(), original.copy(), original.copy()
    prefix = states[:first]
    exterior, after, boundary = original
    before = prefix.mean(axis=0)
    return (
        original,
        np.stack((exterior, after, before)),
        np.stack((before, after, boundary)),
        np.stack((exterior, after, prefix[-1])),
    )
