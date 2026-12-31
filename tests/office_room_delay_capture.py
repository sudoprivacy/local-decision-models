"""Observe a trusted, isolated room preview worker in a single-threaded lab.

No archive is loaded here. Call observe with modules from the already
pinned test build. No prompts or full messages are written to the capture.
"""

import hashlib
import json
import os
from contextlib import contextmanager
from unittest.mock import patch


def _hash(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


@contextmanager
def observe(preview, delay, output):
    """Correlate typed proposals with each original synthetic reply, in order."""
    render = delay.render
    respond = preview.synthetic_response
    rows, pending, seen = [], [], set()

    def record(plan):
        if pending:
            raise ValueError("multiple_delay_plans")
        message = render(plan)
        pending.append(
            dict(
                steps=[dict(target=s.target, action=s.action, value=s.value) for s in plan.steps],
                preserve=sorted(plan.preserve),
            )
        )
        return message

    def inspect_request(request, **kwargs):
        key = request["request_id"]
        if len(rows) >= 16 or key in seen or pending:
            raise ValueError("unexpected_request_order")
        text_digest = _hash(request["text"])
        result = respond(request, **kwargs)
        if (
            result["synthetic_preview"] is not True
            or result["request_id"] != key
            or any(result[k] is not False for k in ("scheduled", "executed", "cloud"))
        ):
            raise ValueError("not_a_synthetic_preview")
        rows.append(
            dict(
                i=len(rows),
                id=key,
                text_sha256=text_digest,
                ui_sha256=_hash(result["message"]),
                proposal=pending.pop() if pending else None,
            )
        )
        seen.add(key)
        return result

    with patch.object(delay, "render", record), patch.object(preview, "synthetic_response", inspect_request):
        yield
    if not rows or pending:
        raise ValueError("incomplete_delay_capture")
    raw = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf8")

    def private_file(path, flags):
        return os.open(path, flags, 0o600)

    with open(output, "xb", opener=private_file) as stream:
        stream.write(raw)
