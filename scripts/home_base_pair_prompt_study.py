"""Isolated, synthetic pair review against the approved local diagnostic package.

Use from a disposable, single-caller Python process only. This does not expose
an endpoint, allow state input, or produce an actionable review or credential.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import uuid
from pathlib import Path

WORKER_SHA256 = "38ba62692a8c7e3d5e5153fd9d9aedc2f2ca26606ddb8281c084e3a7d0fe2036"


def bracket(payload):
    """Mark the two canonical aliases in the instruction, keeping the schema unchanged."""
    targets = payload["targets"]
    if targets != ["灯A", "灯B"]:
        raise ValueError("expected_canonical_pair")
    text = payload["instruction"]
    if not all(alias in text for alias in targets):
        raise ValueError("missing_alias")
    return dict(payload, instruction=re.sub("灯[AB]", lambda m: "「" + m[0] + "」", text))


def named_input(payload):
    """Separate the canonical device list from the unmodified instruction."""
    if payload["targets"] != ["灯A", "灯B"]:
        raise ValueError("expected_canonical_pair")
    text = payload["instruction"]
    if not all(alias in text for alias in payload["targets"]):
        raise ValueError("missing_alias")
    data = {"设备代号": payload["targets"], "用户原话": text}
    return dict(payload, instruction=json.dumps(data, ensure_ascii=False))


def synthetic_review(text, *, mark_aliases=False, structured=False):
    """The worker is already on sys.path in a dedicated diagnostic interpreter."""
    if type(mark_aliases) is not bool or type(structured) is not bool or (mark_aliases and structured):
        raise ValueError("invalid_presentation_arm")
    worker = Path(sys.path[0])
    if (
        not worker.is_file()
        or worker.is_symlink()
        or hashlib.sha256(worker.read_bytes()).hexdigest() != WORKER_SHA256
    ):
        raise RuntimeError("unexpected_review_worker")
    from mentor import local_teacher, native_power, nine_wire, pair_review

    for module in (local_teacher, native_power, nine_wire, pair_review):
        if worker not in Path(module.__file__).parents:
            raise RuntimeError("unexpected_worker_module")
    room = nine_wire.synthetic_room(text)
    lamps = {
        d["display_name"]: [
            d["state"][k] for k in ("power", "brightness_percent", "color_temperature_kelvin")
        ]
        for d in room["devices"]
    }
    request = dict(
        schema=native_power.SCHEMA,
        request_id=uuid.uuid4().hex,
        text=text,
        observed_at=room["observed_at"],
        lamps=lamps,
        pair_only=True,
    )
    # Only the alias stage in the separate worker changes. The raw-name stage,
    # evidence checks, real request binding and answer mapping stay in the package.
    original = local_teacher._decide_roles
    if mark_aliases or structured:
        present = named_input if structured else bracket
        local_teacher._decide_roles = lambda payload: original(present(payload))
    try:
        reply = native_power.pair_opinion(request)
    finally:
        local_teacher._decide_roles = original
    if reply["executed"] is not False or reply["review"] is not None:
        raise ValueError("unexpected_authority")
    return {"request": request, "reply": reply}
