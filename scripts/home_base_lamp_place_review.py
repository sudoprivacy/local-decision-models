"""Compare a trusted, synthetic room roster against an extra location-only veto.

The roster is supplied by the lab, never by the speaker. No action, second
opinion, device reading or reference answer goes to the location reviewer.
"""

import home_base_location_review as place

from ldm.mentor import keep_framing, nine_wire


def evaluate(data, *, room_name, catalog, complete=None, score=None, roles=None):
    if (
        type(catalog) is not tuple
        or len(catalog) != len(nine_wire.LAMPS)
        or any(type(name) is not str for name in catalog)
        or set(catalog) != set(nine_wire.LAMPS)
    ):
        raise ValueError("invalid_lab_roster")

    def veto(text, infer):
        args = place.request(room_name, catalog, text)
        return None if place.extract(infer(*args)) else "location"

    return keep_framing._evaluate(data, complete, score, roles, veto=veto)
