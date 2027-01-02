"""An opt-in native task check for the offline employee power rehearsal.

The callback scores only the original utterance. Neither an affirmative result
nor a partial response can supply a missing action, a device, or permission.
"""

from datetime import UTC, datetime
from time import monotonic

import home_base_mixed_provider as provider
import home_base_native_turn as turn

from ldm.home_base_yeelight import from_snapshot


def agrees(room, text, receipt, roles):
    """Require complete agreement. An explicit hold and a retracted action differ."""
    reading = turn.decode(room, text, receipt)
    expected = reading.roles()
    if not expected or type(roles) is not tuple or len(roles) != 2:
        return False
    return all(type(x) is tuple and len(x) == 2 for x in roles) and sorted(expected) == sorted(roles)


def review_power(room, review, assess):
    """Wrap the existing bound, ineligible-by-default review without editing its packet."""

    def guarded(data):
        started = monotonic()
        original = provider.native_power._binding(data)
        result = review(data)
        if (
            original != provider.native_power._binding(data)
            or original != result["binding"]
            or result["executed"] is not False
            or result["request_id"] != data["request_id"]
            or result["observed_at"] != data["observed_at"]
        ):
            raise ValueError("unbound_original_review")
        evidence = result["evidence"]
        if evidence["source"] != provider.LIGHTING_SOURCE or "steps" not in evidence:
            return result
        steps = evidence["steps"]
        if any(s["operation"] not in ("on", "off") for s in steps):
            return result
        if len(steps) != 2 or evidence["preserve"] or any(set(s) != {"device", "operation"} for s in steps):
            raise ValueError("unexpected_power_shape")
        roles = tuple((s["device"], s["operation"]) for s in steps)
        text = data["text"]
        receipt = assess(text)
        ok = agrees(room, text, receipt, roles)
        if original != provider.native_power._binding(data):
            raise ValueError("changed_review_input")
        observed = datetime.fromisoformat(data["observed_at"])
        if observed.tzinfo is None or not 0 <= (datetime.now(UTC) - observed).total_seconds() <= 5:
            raise ValueError("stale_observation")
        if not ok:
            evidence = dict(source=provider.LIGHTING_SOURCE, reason="ineligible")
        return dict(result, evidence=evidence, elapsed_ms=round((monotonic() - started) * 1000))

    return guarded


def reviewer(*, source, kit_pin, catalog_pin, ask, assess):
    base = provider.reviewer(source=source, kit_pin=kit_pin, catalog_pin=catalog_pin, ask=ask)
    doc = provider.service.catalog(source, catalog_pin)
    room = from_snapshot(
        doc["room"], doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ()))
    )
    return review_power(room, base, assess)
