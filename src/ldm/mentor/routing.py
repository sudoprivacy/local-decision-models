"""Route an advisory request without giving either model a device handle."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter_ns

from .privacy import Context, Exchange, Plan, Rejected


@dataclass(frozen=True, repr=False)
class Advice:
    route: str
    reason: str
    proposal: Plan | None
    teacher_called: bool
    elapsed_ms: dict[str, float]


def advise(
    text: str,
    *,
    context: Callable[[], Context],
    nine: Callable[[str], Plan | None],
    verify: Callable[[Plan], bool],
    teacher: Callable[[dict], str] | None = None,
    outbound_ready: Callable[[], bool] | None = None,
    ttl: float = 30.0,
) -> Advice:
    """Use a trusted local verifier for scope, action and timing checks, independent of model output.

    The optional transport must be bound to a checked mount by the host. The
    readiness function queries that route's enforcement status, never the LLM.
    All results are proposals. The authenticated executor remains separate.
    """
    start = perf_counter_ns()
    spans = {}
    called = False

    def result(route, reason, plan=None):
        spans["total"] = (perf_counter_ns() - start) / 1e6
        return Advice(route, reason, plan, called, spans)

    ctx = context()
    if not all((ctx.actor, ctx.session, ctx.room_version)):
        return result("stop", "invalid_context")
    try:
        local = nine(text)
    except Exception:
        return result("stop", "local_failed")
    spans["local"] = (perf_counter_ns() - start) / 1e6
    verification_start = perf_counter_ns()
    try:
        valid = local is not None and verify(local) is True
    except Exception:
        return result("stop", "verifier_failed")
    if local is not None:
        spans["verify_local"] = (perf_counter_ns() - verification_start) / 1e6
    if valid:
        if context() != ctx:
            return result("stop", "stale_context")
        return result("local", "verified", local)
    if teacher is None or outbound_ready is None:
        return result("stop", "teacher_unavailable")
    then = perf_counter_ns()
    try:
        exchange = Exchange(text, ctx, ttl=ttl)
    except Rejected as exc:
        return result("stop", str(exc))
    try:
        if outbound_ready() is not True:
            return result("stop", "gate_unavailable")
        payload = exchange.payload(context())
        spans["project_and_check"] = (perf_counter_ns() - then) / 1e6
        then = perf_counter_ns()
        called = True
        answer = teacher(payload)
        spans["teacher"] = (perf_counter_ns() - then) / 1e6
        then = perf_counter_ns()
        try:
            plan = exchange.consume(answer, context(), verify)
        except Rejected as exc:
            return result("stop", str(exc))
        spans["restore_and_check"] = (perf_counter_ns() - then) / 1e6
        if context() != ctx:
            return result("stop", "stale_context")
        return result("teacher", "verified", plan)
    except Exception:
        # A transport error may echo the entire payload or credentials.
        return result("stop", "exchange_failed")
    finally:
        exchange.close()
