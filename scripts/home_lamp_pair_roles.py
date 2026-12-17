"""Apply the pair-role model only to actions already proposed for named lamps.

Name offsets bind the model's first and second slots. No action verb, negation,
or conjunction is recognized here. The original row order never selects a lamp.
"""


def pair_positions(raw, names):
    """Align only two unambiguous, unique, literal inventory mentions."""
    if (not isinstance(raw, str) or not all(isinstance(n, str) and n for n in names)
            or len(set(names)) != len(names)):
        return None
    hits = []
    for i, name in enumerate(names):
        start = raw.find(name)
        if start < 0:
            continue
        end = start + len(name)
        if (raw.find(name, start + 1) != -1 or
                (name[-1].isdigit() and end < len(raw) and raw[end].isdigit())):
            return None
        hits.append((start, end, i))
    hits.sort()
    if len(hits) != 2 or hits[0][1] > hits[1][0]:
        return None
    return hits[0][2], hits[1][2]


def narrow(raw, names, ballot, prediction):
    """Only retain a subset with the original direction. Never add or reverse a device."""
    if len(ballot) != len(names) or not set(ballot) <= {"turn_on", "turn_off", "unclear", "preserve"}:
        raise ValueError("Invalid member votes")
    positions = pair_positions(raw, names)
    proposed = {i for i, v in enumerate(ballot) if v in ("turn_on", "turn_off")}
    if positions is None or proposed.isdisjoint(positions) or "unclear" in ballot:
        return list(ballot)
    unclear = ["unclear"] * len(names)
    # A vote spanning mentioned and unmentioned lamps is outside the two-slot contract.
    if not proposed <= set(positions) or prediction is None or prediction == "hold/hold":
        return unclear
    scope, _, direction = prediction.partition("/")
    if direction not in ("on", "off") or scope not in ("first", "second", "both"):
        raise ValueError("Unexpected pair prediction")
    first, second = positions
    wanted = {"first": {first}, "second": {second}, "both": {first, second}}[scope]
    if not wanted <= proposed or any(ballot[i] != "turn_" + direction for i in proposed):
        return unclear
    return [v if i in wanted else "preserve" for i, v in enumerate(ballot)]
