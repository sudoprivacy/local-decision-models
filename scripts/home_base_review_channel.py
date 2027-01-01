"""Coordinate one local room planner and an isolated two-frame language reviewer.

This channel never reads a device or signs a plan. The caller still owns the
fresh snapshots, projection, authorization and all execution checks in Turn.
"""

from contextlib import ExitStack, contextmanager

import home_base_room_service as room
from home_base_keep_session import _exchange

from ldm.mentor import keep_overlap, keep_review


@contextmanager
def coordinate(text, kit_pin, catalog_pin, *, planner, post, exchange):
    """Yield the single-use planner and reviewer callbacks for a full-room Turn."""
    key = room.session_key(kit_pin, catalog_pin, registered_names=True, lamp_sets=True, room_options=True)
    state = "first"
    ids = set()
    review = None
    expected = None
    with ExitStack() as stack:

        def plan(packet):
            nonlocal state, review, expected
            phase, state = state, "closed"
            if phase not in ("first", "confirm"):
                raise ValueError("unexpected_planning_phase")
            room._validate(packet, key, lamp_sets=True)
            if packet["text"] != text or packet["id"] in ids:
                raise ValueError("unexpected_room_request")
            ids.add(packet["id"])
            answer = room.unpack(packet, _exchange(planner, packet))
            if phase == "first":
                review = stack.enter_context(keep_overlap.after_plan(packet, answer, post, exchange))
                if review is not None:
                    (step,) = answer["plan"]["steps"]
                    (keep,) = answer["plan"]["preserve"]
                    expected = keep_review.Opinion(step["device"], step["operation"] == "on", keep)
                    state = "review"
            return answer

        def verify(query):
            nonlocal state
            phase, state = state, "closed"
            if phase != "review":
                raise ValueError("unexpected_review_phase")
            request = keep_review._request(query)
            if request["text"] != text or request["request_id"] in ids:
                raise ValueError("unexpected_review_request")
            ids.add(request["request_id"])
            answer = _exchange(review, query)
            if keep_review.checked(query, answer) == expected:
                state = "confirm"
            return answer

        try:
            yield plan, verify
        finally:
            state = "closed"
