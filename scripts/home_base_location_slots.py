"""Synthetic comparison of the location classifier with fixed roster slots.

No other reviewer gets this view. Mark only device spans resolved against
the original roster. Never discard the surrounding location qualifiers.
"""

from types import SimpleNamespace
from unicodedata import normalize

from home_base_location_review import request

from ldm.home_base import _reference_spans


def roster_view(room, names, text):
    """Return one marker per original slot, including unmentioned devices."""
    request(room, names, text)
    if any(c in normalize("NFKC", value) for value in (room, *names, text) for c in "【】"):
        raise ValueError("ambiguous_location_marker")
    aliases = {n: f"【设备{i}】" for i, n in enumerate(names, 1)}
    devices = tuple(SimpleNamespace(name=n) for n in names)
    chunks = []
    end = 0
    for start, finish, device in _reference_spans(devices, text):
        chunks.extend((text[end:start], aliases[device.name]))
        end = finish
    marked = "".join([*chunks, text[end:]])
    roster = tuple(aliases.values())
    request(room, roster, marked)
    return roster, marked
