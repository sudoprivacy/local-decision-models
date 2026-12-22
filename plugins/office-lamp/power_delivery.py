"""Split a direct power turn only if its authenticated dashboard accepts the receipt.

The only command still runs inside the original synchronous route. Its response
socket, history transaction and device checks never move to another thread.
"""

import asyncio
from contextvars import ContextVar

from langchain.agents.middleware import ModelResponse
from langchain_core.messages import AIMessage

_current = ContextVar("office_lamp_receipt", default=None)


def active():
    return _current.get() is not None


def inference_costs(result):
    """The paired advice includes the scene vote in its reported total."""
    scene = result.get("scene_routing_ms")
    total = result.get("inference_ms")
    if type(scene) is int and type(total) is int and 0 <= scene <= total <= 120000:
        return {"scene_inference_ms": scene, "device_inference_ms": total - scene}
    return {}


class PowerTurn:
    def __init__(self, identity, offer, cancel):
        self.identity = identity
        self.offer = offer
        self.cancel = cancel
        self.loop = asyncio.get_running_loop()
        self.ack = self.loop.create_future()
        self.result = self.loop.create_future()
        self.expected = None
        self.confirmed = False
        self.costs = {}

    def run(self, route, request, context):
        token = _current.set(self)
        try:
            return route(request, context)
        finally:
            _current.reset(token)

    def signal(self, name, goal):
        if not self.ack.done():
            self.ack.set_result((name, goal))


def acknowledge(policy, message, name, binding, goal, *, timings=None):
    """Called only for a positive ACK on the original direct absolute request."""
    turn = _current.get()
    if (turn is None or turn.expected is not None or not binding or type(goal) is not bool
            or turn.identity != (policy["actor"], policy["thread"], message)):
        return
    turn.expected = ("power", binding, not goal, goal)
    # The original worker continues mutating its timings until readback.
    # Copy only bounded duration counters that are already final at ACK.
    if type(timings) is dict:
        turn.costs = {
            k: timings[k] for k in (
                "room_read", "scene_catalog", "room_model", "graph_read_lead_ms",
                "room_ready_ms", "scene_ready_ms", "room_wait_ms",
                "advice_overlap_ms", "early_join_ms", "prepared_wait_ms",
                "after_scene_ms", "early_history_score", "score_before_graph",
                "score_context_ms", "score_context_hidden_ms", "control_to_ack", "graph_identity_lead_ms",
                "score_start_lag_ms", "score_ids_tail_ms", "score_history_tail_ms", "score_resume_ms",
                "score_binding_ms", "score_conflict_check_ms", "score_handoff_ms",
                "scene_inference_ms", "device_inference_ms", "control_connect", "lamp_to_submit",
            ) if type(timings.get(k)) is int and 0 <= timings[k] <= 120000
        }
    try:
        turn.loop.call_soon_threadsafe(turn.signal, name, goal)
    except RuntimeError:
        pass  # The worker still consumes and verifies the receipt on shutdown.


def recorded(policy, message, event):
    turn = _current.get()
    if (turn is not None and turn.expected is not None and event == turn.expected
            and turn.identity == (policy["actor"], policy["thread"], message)):
        turn.confirmed = True


class DashboardPower:
    """One registered conversation. Never wait for a push under the same session lock."""

    def __init__(self):
        self.pending = self.worker = None

    def busy(self):
        return self.pending is not None and not self.pending.done()

    async def wait(self):
        while self.busy():
            # Worker settlement precedes delivery, which may queue behind this turn.
            await asyncio.shield(self.pending)

    async def route(self, ticket, route, request, context):
        if ticket is None or ticket.cancel.is_set():
            return await asyncio.to_thread(route, request, context)
        task = asyncio.create_task(asyncio.to_thread(ticket.run, route, request, context))
        self.worker = task
        self.pending = ticket.result

        def finish(worker):
            succeeded = not worker.cancelled() and worker.exception() is None and ticket.confirmed
            if not ticket.result.done():
                ticket.result.set_result(succeeded)
            if self.pending is ticket.result:
                self.pending = self.worker = None

        task.add_done_callback(finish)
        # asyncio.wait does not cancel the field reader if the dashboard disconnects.
        await asyncio.wait((task, ticket.ack), return_when=asyncio.FIRST_COMPLETED)
        if not task.done() and not ticket.cancel.is_set():
            name, goal = ticket.ack.result()
            message = ticket.identity[-1]
            # The dashboard can display this event and the later readback in
            # one bubble. Keep the first statement true after settlement too.
            provisional = AIMessage(
                content=f"网关已收到{'打开' if goal else '关闭'}「{name}」的指令。灯态以读回结果为准。",
                additional_kwargs={"office_power_ack_for": message},
                response_metadata={"office_room_timing": ticket.costs},
            )
            try:
                if ticket.offer(message, name, goal, ticket.result) is True:
                    return ModelResponse(result=[provisional])
            except Exception:
                pass  # A missing delivery path falls back to the same final response.
        return await asyncio.shield(task)
