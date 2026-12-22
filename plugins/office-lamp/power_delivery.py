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
    def __init__(self, identity, offer, cancel, *, offer_group=None):
        self.identity = identity
        self.offer = offer
        self.offer_group = offer_group
        self.group = None
        self.group_result = None
        self.detached = False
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


def group_ack(policy, message, members, goal, timings):
    """Only a positive packet ACK for an already approved same-turn lamp group."""
    turn = _current.get()
    if (turn is None or not callable(turn.offer_group) or turn.expected is not None
            or turn.identity != (policy["actor"], policy["thread"], message) or type(goal) is not bool):
        return
    names = tuple(m["name"] for m in members)
    if (not 2 <= len(names) <= 16 or len(set(names)) != len(names)
            or not all(type(m["before"]) is bool for m in members)):
        return
    writes = sum(m["before"] != goal for m in members)
    if not writes:
        return
    turn.expected = turn.group = (names, goal, writes)
    turn.costs = {k: timings[k] for k in ("group_ack_ms", "group_dispatch_to_ack_ms")
                  if type(timings.get(k)) is int and 0 <= timings[k] <= 120000}
    turn.loop.call_soon_threadsafe(turn.signal, names, goal)


def current_group(policy, message):
    turn = _current.get()
    if turn and turn.group and turn.identity == (policy["actor"], policy["thread"], message):
        return turn
    return None


def group_recorded(turn, meta):
    # Called only after the batch transaction AND the history boundary commit.
    names, _, writes = turn.group
    report = meta.get("office_batch_readback", {})
    timing = meta.get("office_batch_timing", {})
    score = meta.get("office_batch_score", {})
    if (timing.get("same_turn_group") is not True or score.get("source") != "approved_repeat"
            or score.get("selected_members") != len(names) or report.get("targets") != len(names)
            or timing.get("verified_writes") != report.get("verified_writes")):
        return
    count = report["verified_writes"]
    matched = report.get("at_goal")
    changed = report.get("retained_lamps_changed")
    ok = (report.get("status") == "verified" and report.get("write_receipts_complete", True) is True
          and count == writes and matched == len(names) and changed == 0)
    turn.group_result = (ok, count, matched, changed, {})


def group_costs(policy, message, meta):
    turn = current_group(policy, message)
    if turn is None or turn.group_result is None:
        return
    # No text, device bindings or actor information goes to the notification worker.
    metrics = turn.group_result[-1]
    for section, keys in (
        ("office_room_timing", ("room_read", "scene_catalog", "room_model", "room_model_inference_ms",
                                "scene_catalog_inference_ms", "total_ms", "ledger_claim_end_ms")),
        ("office_batch_timing", ("group_ack_ms", "group_dispatch_to_ack_ms", "group_dispatch_ms",
                                 "group_partial_ms", "final_room_read_ms", "total_ms")),
    ):
        data = meta.get(section, {})
        metrics[section] = {k: data[k] for k in keys if type(data.get(k)) is int and 0 <= data[k] <= 120000}


def recorded(policy, message, event):
    turn = _current.get()
    if (turn is not None and turn.expected is not None and event == turn.expected
            and turn.identity == (policy["actor"], policy["thread"], message)):
        turn.confirmed = True


class DashboardPower:
    """One registered conversation. Never wait for a push under the same session lock."""

    def __init__(self):
        self.pending = self.worker = self.group = self.single = None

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
            completed = not worker.cancelled() and worker.exception() is None
            succeeded = completed and ticket.confirmed
            if ticket.group:
                succeeded = ticket.group_result if completed else None
            if not ticket.result.done():
                ticket.result.set_result(succeeded)
            if self.pending is ticket.result:
                self.pending = self.worker = self.group = self.single = None

        task.add_done_callback(finish)
        # asyncio.wait does not cancel the field reader if the dashboard disconnects.
        await asyncio.wait((task, ticket.ack), return_when=asyncio.FIRST_COMPLETED)
        if not task.done() and not ticket.cancel.is_set():
            name, goal = ticket.ack.result()
            message = ticket.identity[-1]
            if ticket.group:
                names, goal, writes = ticket.group
                provisional = AIMessage(
                    content=f"网关已收到{'打开' if goal else '关闭'}{'、'.join(names)}的指令。灯态以整组读回为准。",
                    additional_kwargs={"office_group_ack_for": message},
                    response_metadata={"office_batch_timing": {**ticket.costs, "same_turn_group": True}},
                )
                try:
                    accepted = ticket.offer_group(message, names, goal, writes, ticket.result) is True
                except Exception:
                    accepted = False
                if accepted:
                    ticket.detached = True
                    self.group = ticket.identity
                    return ModelResponse(result=[provisional])
                return await asyncio.shield(task)
            # The dashboard can display this event and the later readback in
            # one bubble. Keep the first statement true after settlement too.
            provisional = AIMessage(
                content=f"网关已收到{'打开' if goal else '关闭'}「{name}」的指令。灯态以读回结果为准。",
                additional_kwargs={"office_power_ack_for": message},
                response_metadata={"office_room_timing": ticket.costs},
            )
            try:
                # Only opt in if the dashboard also understands the new
                # contract. A legacy host retains its original session lock.
                queries = (callable(ticket.offer_group)
                           and getattr(ticket.offer, "supports_power_query", False) is True)
                options = {"allow_queries": True} if queries else {}
                if ticket.offer(message, name, goal, ticket.result, **options) is True:
                    if queries:
                        self.single = ticket.identity
                    return ModelResponse(result=[provisional])
            except Exception:
                pass  # A missing delivery path falls back to the same final response.
        return await asyncio.shield(task)
