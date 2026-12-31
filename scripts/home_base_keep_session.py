"""Join two room scores with independent opinions for a single named power change.

This experiment only produces advice. The caller owns the authenticated
transports, fresh room observations, staff identity and execution policy.
Each method consumes a stage before doing any I/O. Never retry as a single
lamp when a pair is rejected.
"""

from copy import deepcopy
from datetime import UTC, datetime

import home_base_lamp_session as lamps
import home_base_room_service as service
from home_base_prepare import encoded

from ldm.mentor import keep_review, native_power, nine_wire


def _exchange(call, request):
    raw = encoded(request)
    response = deepcopy(call(request))
    if encoded(request) != raw:
        raise ValueError("mutated_model_request")
    return response


class Turn:
    def __init__(self, text, room, source, catalog_pin, kit_pin, planner, reviewer):
        self.text, self.room = text, room
        self.source, self.catalog_pin, self.kit_pin = source, catalog_pin, kit_pin
        self.planner, self.reviewer = planner, reviewer
        self.stage = "initial"
        self.opinion = None

    def _consume(self, stage):
        previous, self.stage = self.stage, "closed"
        if previous != stage:
            raise ValueError("invalid_review_order")

    def score(self, text, observation, *, confirmation=False):
        """No write-shaped output for deferred, ambiguous or unrepresentable requests."""
        self._consume("confirm" if confirmation else "initial")
        if text != self.text:
            raise ValueError("different_request")
        snap = deepcopy(observation)
        options = dict(registered_names=True, lamp_sets=True)
        packet = service.packet(self.kit_pin, self.catalog_pin, text, **options)
        answer = _exchange(self.planner, packet)
        plan = service.unpack(packet, answer)["plan"]
        projection = lamps.project(
            packet,
            answer,
            text,
            snap,
            room=self.room,
            now=datetime.now(UTC),
            source=self.source,
            catalog_pin=self.catalog_pin,
            kit_pin=self.kit_pin,
            **options,
        )
        if snap != observation:
            raise ValueError("sample_changed")
        result = dict(
            mode="advice",
            model="home-decision-9b",
            executed=False,
            observed_at=snap["observed_at"],
            inference_ms=plan["inference_ms"],
            target=None,
            action="hold",
        )
        if (
            projection.status not in ("proposed", "already_at_goal")
            or len(projection.goals) != 1
            or len(projection.preserve) != 1
        ):
            return result
        (change,) = projection.goals
        (keep,) = projection.preserve
        names = {n for n in nine_wire.LAMPS if n in text}
        if (
            change.field != "power"
            or type(change.value) is not bool
            or names != {change.name, keep}
            or {n for n, *_ in projection.initial} != set(nine_wire.LAMPS)
            or {d["display_name"]: d["label"] for d in snap["devices"] if d["product_type"] == 3}
            != nine_wire.LAMPS
        ):
            return result
        if confirmation:
            if (
                packet["id"] in (self.packet_id, self.review_id)
                or plan["request_binding"] != self.binding
                or projection != self.projection
                or datetime.fromisoformat(self.stamp) >= datetime.fromisoformat(result["observed_at"])
            ):
                raise ValueError("changed_confirmation")
        else:
            self.packet_id = packet["id"]
            self.binding = plan["request_binding"]
            self.projection = projection
            self.stamp = result["observed_at"]
            self.stage = "pair"
        return dict(result, target=change.label, action="turn_on" if change.value else "turn_off")

    def pair(self, request):
        """Return the original bound pair verdict. Keep the separate blind opinion private."""
        self._consume("pair")
        expected = {n: [p, b, k] for n, p, b, k in self.projection.initial}
        if (
            request.get("pair_only") is not True
            or request.get("text") != self.text
            or request.get("schema") != native_power.SCHEMA
            or request.get("observed_at") != self.stamp
            or native_power._binding(request.get("lamps")) != native_power._binding(expected)
            or request.get("request_id") == self.packet_id
        ):
            raise ValueError("different_review_sample")
        query = dict(request, schema=keep_review.SCHEMA)
        del query["pair_only"]
        keep_review._request(query)
        reply = _exchange(self.reviewer, query)
        opinion = keep_review.checked(query, reply)
        (change,) = self.projection.goals
        if opinion == keep_review.Opinion(change.name, change.value, self.projection.preserve[0]):
            self.opinion = opinion
        self.review_id = request["request_id"]
        self.stage = "opinion"
        return reply["pair"]

    def agreement(self, text, observation):
        """A second score still has to confirm this agreement on a new observation."""
        self._consume("opinion")
        if (
            text != self.text
            or observation["observed_at"] != self.stamp
            or lamps._lighting(observation)
            != {
                n: dict(power=p, brightness_percent=b, color_temperature_kelvin=k)
                for n, p, b, k in self.projection.initial
            }
        ):
            raise ValueError("different_review_sample")
        if self.opinion is None:
            return None
        self.stage = "confirm"
        return self.opinion
