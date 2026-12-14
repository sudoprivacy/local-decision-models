"""Score frozen two-turn reservations against a real isolated residential model."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import argparse

from scene_booking_pending import bind_time, resolve_time


def evaluate(scorer, packet, output):
    from provider import TiedDecision

    with output.open("x", encoding="utf8", buffering=1) as log:
        for case in packet:
            now = datetime.fromisoformat(case["now"])
            scenes, bookings = case["scenes"], case["bookings"]
            owner = ("employee", "thread")
            for reverse in (False, True):
                timings = []

                def choose(state, question, options):
                    if reverse:
                        options = dict(reversed(options.items()))
                    start = perf_counter()
                    try:
                        votes, _ = scorer.option_votes([(state, question, options)], "default")
                        return next(votes)
                    except TiedDecision:
                        return None
                    finally:
                        timings.append(round(1000 * (perf_counter() - start), 1))

                pending = bind_time(case["raw"], owner, now, scenes, bookings, choose, times=case["times"])
                first_ms = timings[:]
                for i, reply in enumerate(case["replies"]):
                    timings.clear()
                    at = datetime.fromisoformat(reply["at"])
                    result, proposal = resolve_time(reply["raw"], pending, owner, at, scenes, bookings, choose,
                                                    clock_evidence=reply["clock_evidence"])
                    row = {"case": case["id"], "reply": i, "reverse": reverse,
                           "scope": [pending.operation, pending.target] if pending else None,
                           "outcome": result, "proposal": proposal, "bind_ms": first_ms, "reply_ms": timings[:]}
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("digest")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.packet.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.digest:
        raise ValueError("frozen packet digest differs")
    from provider import Scorer
    config = SimpleNamespace(
        base_model=Path("/work/model"), adapter=Path("/fixture/adapter"), bundle=Path("/fixture/bundle"),
        row_id="original-null-0-0-0", demo_database=args.output.parent / "synthetic.sqlite",
        purpose_adapter=Path("/fixture/curtain-intent"), member_adapter=Path("/fixture/lamp-members"),
        scene_intent_adapter=Path("/fixture/scene-intent"), prefill_graph=True, expand_nf4=True,
        choice_readout=True, last_token_readout=True,
    )
    evaluate(Scorer(config), json.loads(raw), args.output)


if __name__ == "__main__":
    main()
