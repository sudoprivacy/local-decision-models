"""Concurrent diagnostic for the complete 9B plan and the blind pair review.

This is private offline evidence only. It skips the employee's legacy single-
operation scorer and cannot issue a field score or an actuator request.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime
from time import perf_counter_ns
from uuid import uuid4

import home_base_mixed_provider as provider
from home_base_mixed_assessment import _bound, _lamps

from ldm.mentor import native_power, nine_wire


def measure(text, *, pair, ask, source, kit, catalog):
    """Run independent calls on a fixed synthetic room, never pass answers between them."""
    provider.service.packet(kit, catalog, text, **provider.FLAGS)
    names = {n for n in nine_wire.LAMPS if n in text}
    tape = {}

    def capture(raw):
        packet, answer = ask(raw)
        tape.update(packet=deepcopy(packet), answer=deepcopy(answer))
        return packet, answer

    review = provider.reviewer(source=source, kit_pin=kit, catalog_pin=catalog, ask=capture)
    query = dict(
        schema=native_power.SCHEMA,
        text=text,
        request_id=uuid4().hex,
        observed_at=datetime.now(UTC).isoformat(),
        lamps=_lamps(nine_wire.synthetic_room(text)),
    )
    native_power._validate(query)
    primary = dict(
        query,
        mixed_plan=dict(
            kit=kit, catalog=catalog, labels=dict(nine_wire.LAMPS), contract=provider.GUARDED_SOURCE
        ),
    )
    independent = dict(query, request_id=uuid4().hex, pair_only=True)
    start = perf_counter_ns()

    def timed(fn, request):
        before = perf_counter_ns()
        reply = fn(deepcopy(request))
        _bound(request, reply)
        return dict(request=request, reply=reply, start_ns=before - start, end_ns=perf_counter_ns() - start)

    with ThreadPoolExecutor(max_workers=2) as pool:
        planned = pool.submit(timed, review, primary)
        second = pool.submit(timed, pair, independent) if len(names) == 2 else None
        one = planned.result()
        two = second.result() if second else None
    duration = perf_counter_ns() - start
    return dict(
        schema="home.synthetic.parallel-review.v1",
        executed=False,
        plan=one,
        pair=two,
        worker=tape,
        elapsed_ns=duration,
    )
