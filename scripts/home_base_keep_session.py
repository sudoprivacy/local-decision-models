"""Join two room scores with independent opinions for named lamp power changes.

This experiment only produces advice. The caller owns the authenticated
transports, fresh room observations, staff identity and execution policy.
Each method consumes a stage before doing any I/O. Never retry as a single
lamp when a pair is rejected.
"""

from copy import deepcopy
from datetime import UTC, datetime
from time import monotonic

import home_base_lamp_session as lamps
import home_base_office_room as office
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
    def __init__(
        self,
        text,
        room,
        source,
        catalog_pin,
        kit_pin,
        planner,
        reviewer,
        *,
        room_options=False,
        named_groups=False,
    ):
        if (
            type(room_options) is not bool
            or type(named_groups) is not bool
            or (named_groups and not room_options)
        ):
            raise ValueError("invalid_session_options")
        self.text, self.room = text, room
        self.source, self.catalog_pin, self.kit_pin = source, catalog_pin, kit_pin
        self._room_options = room_options
        self._named_groups = named_groups
        self.planner, self.reviewer = planner, reviewer
        self.stage = "initial"
        self.opinion = None
        self._intent = None

    def _consume(self, stage):
        previous, self.stage = self.stage, "closed"
        if previous != stage:
            self._intent = None
            raise ValueError("invalid_review_order")

    def _ask(self, text):
        packet = service.packet(
            self.kit_pin,
            self.catalog_pin,
            text,
            registered_names=True,
            lamp_sets=True,
            room_options=self._room_options,
        )
        return packet, _exchange(self.planner, packet)

    def prepare_intent(self):
        """Plan against a state-free directory once. No device observation or field score yet."""
        self._consume("initial")
        if not self._room_options:
            raise ValueError("room_options_required")
        start = monotonic()
        packet, answer = self._ask(self.text)
        service.unpack(packet, answer)
        self._intent = packet, answer, start, datetime.now(UTC)
        self.stage = "observe"

    def score(self, text, observation, *, confirmation=False):
        """No write-shaped output for deferred, ambiguous or unrepresentable requests."""
        intent, self._intent = self._intent, None
        self._consume("confirm" if confirmation else "observe" if intent is not None else "initial")
        if text != self.text:
            raise ValueError("different_request")
        snap = deepcopy(observation)
        options = dict(registered_names=True, lamp_sets=True, room_options=self._room_options)
        if intent is None:
            packet, answer = self._ask(text)
        else:
            packet, answer, start, prepared = intent
            observed = datetime.fromisoformat(snap["observed_at"])
            if not (
                0 <= monotonic() - start <= 5
                and observed.tzinfo is not None
                and prepared < observed <= datetime.now(UTC)
            ):
                raise ValueError("invalid_intent_observation")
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
        if self._room_options and any(row.get("online") is not True for row in snap["devices"]):
            raise ValueError("unverified_room")
        result = dict(
            mode="advice",
            model="home-decision-9b",
            executed=False,
            observed_at=snap["observed_at"],
            inference_ms=plan["inference_ms"],
            target=None,
            action="hold",
        )
        if projection.status not in ("proposed", "already_at_goal"):
            return result
        names = {n for n in nine_wire.LAMPS if n in text}
        goals = projection.goals
        if (
            len(names) != 2
            or names != {g.name for g in goals} | set(projection.preserve)
            or {n for n, *_ in projection.initial} != set(nine_wire.LAMPS)
            or {d["display_name"]: d["label"] for d in snap["devices"] if d["product_type"] == 3}
            != nine_wire.LAMPS
            or any(g.field != "power" or type(g.value) is not bool for g in goals)
        ):
            return result
        if len(goals) == 1 and len(projection.preserve) == 1:
            selection = dict(target=goals[0].label)
        elif (
            self._named_groups
            and len(goals) == 2
            and not projection.preserve
            and goals[0].value is goals[1].value
        ):
            from home_base_collective_session import selected_group

            group = selected_group(names, [(label, n) for n, label in nine_wire.LAMPS.items()])
            if not group:
                return result
            selection = dict(
                target="group",
                group=group,
                members=[g.label for g in goals],
                room_model_format="scenes/lamp_goals",
            )
        else:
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
            if self._room_options:
                self._sample_digest = service.sha(encoded(snap))
            self.stage = "pair"
        return dict(result, **selection, action="turn_on" if goals[0].value else "turn_off")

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
        if len(self.projection.goals) == 2:
            expected_goals = {
                g.name: dict(op="on" if g.value else "off", value=None) for g in self.projection.goals
            }
            if reply["pair"]["evidence"].get("goals") == expected_goals:
                # The plugin still compares both labels and requires its own
                # group approval, new observation and a fresh full score.
                self.review_id = request["request_id"]
                self.stage = "confirm"
            return reply["pair"]
        (change,) = self.projection.goals
        if opinion == keep_review.Opinion(change.name, change.value, self.projection.preserve[0]):
            self.opinion = opinion
        self.review_id = request["request_id"]
        self.stage = "opinion"
        return reply["pair"]

    def agreement(self, text, observation):
        """A second score still has to confirm this agreement on a new observation."""
        self._consume("opinion")
        if self._room_options:
            if self._sample_digest != service.sha(encoded(observation)):
                raise ValueError("different_review_sample")
            office.observed_catalog(
                service.catalog(self.source, self.catalog_pin), observation, datetime.now(UTC)
            )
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
