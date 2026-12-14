"""Compare a scheduled-scene tool proposal and its model review on the same synthetic turn.

The input contains an office-local reference clock, registered scenes, owned
bookings and original user turns. The model endpoints are isolated loopback
calls. Neither decision invokes any MossWork tool.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import sys

from replay_scene_mentor_chat import replay
from scene_booking_mentor import (
    booking_context, booking_tools, native_proposal, request_messages,
    review_request, review_tools, reviewed_calls,
)


def evaluate(case, scenes, bookings, now, *, check_clock=False):
    ident = case["id"]
    messages = request_messages(case["text"], scenes, bookings, now, pending=case.get("pending"))
    draft = replay({"id": ident, "messages": messages}, booking_tools())
    calls = draft.get("calls", [])
    outcome = {"id": ident, "draft": calls, "draft_ms": draft.get("ms"), "calls": calls, "reviewed": False}
    try:
        proposal = native_proposal(calls, scenes, bookings, now)
    except (KeyError, ValueError, TypeError):
        outcome["calls"] = []
        return outcome
    if proposal is not None:
        fn = calls[0]["function"]
        selection = {"工具": fn["name"], "参数": json.loads(fn["arguments"])}
        check = review_request(messages, selection, booking_context(scenes, bookings, now))
        verdict = replay({"id": ident, "messages": check}, review_tools())
        outcome.update(reviewed=True, review=verdict.get("calls", []), review_ms=verdict.get("ms"),
                       calls=reviewed_calls(calls, verdict.get("calls", [])))
        if check_clock:
            from scene_booking_clock import check_reviewed_clock

            outcome["calls"] = check_reviewed_clock(outcome["calls"], case["text"], now)
    return outcome


def main():
    packet = json.load(sys.stdin)
    now = datetime.fromisoformat(packet["now"])
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(evaluate, row, packet["scenes"], packet["bookings"], now,
                               check_clock=packet.get("check_clock", False)) for row in packet["rows"]]
        for future in futures:
            print(json.dumps(future.result(), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
