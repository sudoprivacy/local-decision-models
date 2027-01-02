"""Compare a local mixed lighting proposal with independent test observations.

This is a lab adapter. It describes changes or verifies readback, with no
actuator, transport, grant or action signature. Never reduce a pair to a
single command when a field, member or prerequisite is unavailable.
"""

from dataclasses import dataclass
from datetime import datetime

import home_base_office_room as office
import home_base_room_service as service
from home_base_read_session import _fields

from ldm import home_base as home
from ldm.home_base_scope import target_conflict
from ldm.home_base_yeelight import from_snapshot

_FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)


def _snapshot(doc, observed, now):
    office.observed_catalog(doc, observed, now)
    out = {}
    for row in observed["devices"]:
        if row.get("online") is not True:
            raise ValueError("incomplete_test_room")
        if row["product_type"] == 138:
            continue  # sensor values are not constant
        state = row["state"]
        fields = _fields(row, "status")
        if row["product_type"] in (7, 13) and any(
            type(v) is not bool for v in state["channel_power"].values()
        ):
            raise ValueError("unknown_contact_state")
        if row["product_type"] == 6:
            target = state.get("target_position_percent")
            if type(target) is not int or target != fields["position_percent"]:
                raise ValueError("moving_test_room")
            fields["target_position_percent"] = target
        for field, value in fields.items():
            out[row["label"], field] = value
    return out


@dataclass(frozen=True, repr=False)
class Projection:
    before: tuple
    goals: tuple
    preserve: tuple
    observed_at: datetime
    catalog_pin: str

    @property
    def changes(self):
        current = dict(self.before)
        return tuple((key, value) for key, value in self.goals if current[key] is not value)

    def check(self, observed, *, source, now, after=None):
        """Return the sample time for a later restore comparison or raise on mismatch."""
        doc = service.catalog(source, self.catalog_pin)
        state = _snapshot(doc, observed, now)
        stamp = datetime.fromisoformat(observed["observed_at"])
        if after is not None and (after.utcoffset() is None or after <= self.observed_at):
            raise ValueError("invalid_restore_boundary")
        if stamp <= (self.observed_at if after is None else after):
            raise ValueError("reused_observation")
        expected = dict(self.before)
        if after is None:
            expected.update(self.goals)
        if state != expected:
            raise ValueError("different_test_readback")
        return stamp


def project(request, answer, text, observed, *, source, catalog_pin, kit_pin, room, now):
    """Return a full test projection or None for proposals outside this shape."""
    doc, plan = office.session_advice(request, answer, text, source, catalog_pin, kit_pin, **_FLAGS)
    if room != doc["room"]:
        raise ValueError("different_request")
    if plan["route"] != "write" or answer["scope_batches"] or answer["batches"] != 1:
        return None
    record, reverse = service._view(doc, text, service._registered_names(doc))
    layout = from_snapshot(
        room, record["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ()))
    )
    refs = home._reference_spans(layout.devices, text)
    if len(refs) != 2 or {d.kind for _, _, d in refs} not in ({"lamp", "panel"}, {"lamp", "relay"}):
        return None
    members = {reverse.get(d.name, d.name): d for _, _, d in refs}
    if set(members) != {step["device"] for step in plan["steps"]} | set(plan["preserve"]):
        raise ValueError("incomplete_mixed_advice")
    codes = []
    goals = []
    catalog = office._catalog(doc["snapshot"]["devices"])
    for step in plan["steps"]:
        name, op = step["device"], step["operation"]
        device = members[name]
        label, pt, channels = catalog[name]
        if op in ("on", "off") and pt == 3:
            field, value = "power", op == "on"
        elif op in ("backlight_on", "backlight_off") and pt in (7, 13):
            field, value = "backlight_on", op == "backlight_on"
        elif op in ("open", "close") and pt in (7, 13):
            ch = str(step["channel"])
            if ch not in channels:
                raise ValueError("missing_mixed_channel")
            field, value = "channel_power." + ch, op == "close"
            op += ":" + ch
        else:
            return None
        codes.append((device.name, op))
        goals.append(((label, field), value))
    keep = tuple(plan["preserve"])
    decision = home.Decision("write", tuple(codes), tuple(members[x].name for x in keep))
    if target_conflict(layout, text, decision, tuple(doc["registered_rooms"])):
        raise ValueError("different_mixed_address")
    state = _snapshot(doc, observed, now)
    return Projection(
        tuple(sorted(state.items())),
        tuple(goals),
        tuple(catalog[x][0] for x in keep),
        datetime.fromisoformat(observed["observed_at"]),
        catalog_pin,
    )
