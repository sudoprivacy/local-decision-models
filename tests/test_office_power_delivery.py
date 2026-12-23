"""Check two-stage dashboard replies against a real loopback server and a synthetic lamp."""

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import Future
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class PowerDeliveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        src = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
        spec = importlib.util.spec_from_file_location("delivery_plugin", src, submodule_search_locations=[str(src.parent)])
        self.mod = p = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: p}))
        spec.loader.exec_module(p)
        from delivery_plugin import room_power_history

        self.history = room_power_history
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        key = root / "score"
        key.write_bytes(b"fixture-key" * 5)
        self.release = threading.Event()
        self.headers = threading.Event()
        self.posts = []
        self.ack = "1"
        self.status = 200
        self.goal = True
        self.model_costs = {"scene_routing_ms": 2, "inference_ms": 5}
        self.mutate = {}
        self.disconnect = False
        self.direct = True
        self.restoring = False
        parent = self

        class Field(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                parent.posts.append((self.path, self.headers.get("X-Office-Observe-Power"), body["message"]))
                data = dict(environment="office", message=body["message"], lamp_name="吊灯",
                            target_handle="c" * 64, model_action="turn_on" if parent.goal else "turn_off",
                            requested_power=parent.goal, status="power_observed", power_after=parent.goal,
                            executed=True, gateway_ack=True)
                data.update(parent.mutate)
                raw = json.dumps(data).encode()
                self.send_response(parent.status)
                self.send_header("Content-Length", str(len(raw)))
                if parent.ack:
                    self.send_header("X-Office-Power-Ack", parent.ack)
                self.end_headers()
                self.wfile.flush()
                parent.headers.set()
                if parent.release.wait(10) and not parent.disconnect:
                    self.wfile.write(raw)

        site = HTTPServer(("127.0.0.1", 0), Field)
        t = threading.Thread(target=site.serve_forever, args=(0.02,), daemon=True)
        t.start()
        self.addCleanup(site.server_close)
        self.addCleanup(t.join)
        self.addCleanup(site.shutdown)
        cfg = root / "binding.json"
        self.policy = dict(actor="1", thread="room", host="127.0.0.1", port=site.server_port, service_key="test-key",
                           web_score_key_file=str(key), room_named_lamp_control=True, room_advice=True)
        cfg.write_text(json.dumps(self.policy), encoding="utf8")
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=str(root), MOSSWORK_LAMP_BINDING=str(cfg)))
        self.req = SimpleNamespace(runtime=SimpleNamespace(control=object(), stream_writer=Mock()),
                                   state={"messages": [p.HumanMessage(content="开吊灯", id="m")]})
        self.mw = p.LampTurn()
        self.addAsyncCleanup(self.mw.power.wait)
        self.addCleanup(self.release.set)
        self.enterContext(patch.object(p, "runtime_config", return_value={"configurable": {"user": 1, "thread_id": "room"}}))
        self.offer = Mock(return_value=True)
        self.cancel = asyncio.Event()
        self.identity = ("1", "room", "m")

        def decision(req, policy, text, message, history, _enabled, timings, *_args, **kwargs):
            row = dict(product_type=3, display_name="吊灯", online=True,
                       state=dict(power=not self.goal, brightness_percent=60, color_temperature_kelvin=4000))
            room = dict(absolute_lamp_power=True, observed_at=datetime.now(timezone.utc).isoformat(),
                        devices=[row], lamp_bindings={"吊灯": dict(bound=True, target_handle="c" * 64)})
            score = dict(mode="advice", model="home-decision-9b", action="turn_on" if self.goal else "turn_off",
                         executed=False, **self.model_costs)
            timings.update(scene_catalog=19, room_model=27)
            return p.room_power_turn(req, policy, message, text, history, room, row, score, self.goal, timings,
                                     direct=self.direct, restoring=self.restoring)

        self.enterContext(patch.object(p, "_route_room", side_effect=decision))

    async def start(self, *, armed=True):
        p = self.mod
        if armed:
            p._early_read.slot = (self.req.runtime.control, "m", Future(), Future())
            p._early_read.power_slot = p.power_delivery.PowerTurn(self.identity, self.offer, self.cancel)
        task = asyncio.create_task(self.mw.awrap_model_call(self.req, None))
        self.assertTrue(await asyncio.to_thread(self.headers.wait, 3), task.exception() if task.done() else None)
        self.assertEqual(self.posts, [("/absolute-lamp-turn", "1", "m")])
        return task

    async def provisional(self):
        response = await asyncio.wait_for(await self.start(), 2)
        msg = response.result[0]
        self.assertEqual(msg.additional_kwargs, {"office_power_ack_for": "m"})
        action = "打开" if self.goal else "关闭"
        self.assertEqual(msg.content, f"网关已收到{action}「吊灯」的指令。灯态以读回结果为准。")
        self.assertNotIn("正在核对", msg.content)
        self.assertNotIn("已读回", msg.content)
        self.assertEqual(self.history.begin(self.policy, "m", "开吊灯"), "pending")
        self.assertTrue(self.mw.power.busy())
        self.offer.assert_called_once()
        message, label, goal, future = self.offer.call_args.args
        self.assertEqual((message, label, goal), ("m", "吊灯", self.goal))
        self.assertFalse(future.done())
        return future

    async def test_ack_snapshots_only_numeric_timings_before_settlement(self):
        p = self.mod
        turn = p.power_delivery.PowerTurn(self.identity, self.offer, self.cancel)
        gap = {"score_start_lag_ms": 1, "score_ids_tail_ms": 2, "score_history_tail_ms": 3,
               "score_resume_ms": 4, "score_binding_ms": 5, "score_conflict_check_ms": 6,
               "score_handoff_ms": 7, "score_context_hidden_ms": 30,
               "score_key_ms": 1, "score_binding_stat_ms": 0, "score_binding_read_ms": 3,
               "score_binding_decode_ms": 1, "score_model_check_ms": 0, "score_binding_cpu_ms": 2}
        timing = {**gap, "score_before_graph": 1, "room_model": 420, "early_history_score": True,
                  "graph_identity_lead_ms": 113, "control_to_ack": -2, "content": "private", "room_read": 300000}
        def signal(*args):
            ms = {"probe": 6.01, "observe": 35, "renew": 0, "node": True, "discovery": float("nan"),
                  "topology": -2, "resolve": 120001, "device": 123}
            p.power_delivery.remember_read(self.policy, "m", ms)
            ms["observe"] = 17
            p.power_delivery.remember_read(self.policy, "other", ms)
            p.power_delivery.acknowledge(self.policy, "m", "吊灯", "bound", True, timings=timing)
        turn.run(signal, None, None)
        timing.update(room_model=12345)
        self.assertEqual(turn.room_read, {"probe": 6.01, "observe": 35, "renew": 0})
        self.assertEqual(turn.costs, {**gap, "score_before_graph": 1, "room_model": 420, "graph_identity_lead_ms": 113})
        task = await self.start()
        msg = (await task).result[0]
        costs = msg.response_metadata["office_room_timing"]
        self.assertIn("control_to_ack", costs)
        self.assertEqual((costs["scene_catalog"], costs["room_model"]), (19, 27))
        self.assertEqual((costs["scene_inference_ms"], costs["device_inference_ms"]), (2, 3))
        self.assertNotIn("office_room_timing", msg.content)
        self.release.set()
        await self.mw.power.wait()

    async def test_no_split_when_only_the_total_is_known(self):
        self.model_costs = {"inference_ms": 5}
        task = await self.start()
        msg = (await task).result[0]
        costs = msg.response_metadata["office_room_timing"]
        self.assertNotIn("scene_inference_ms", costs)
        self.assertNotIn("device_inference_ms", costs)
        self.release.set()
        await self.mw.power.wait()

    def test_inconsistent_inference_costs_do_not_create_a_split(self):
        for scene, total in [(6, 5), (True, 5), (1, False), (-1, 5), (0, 120001), (None, 5)]:
            with self.subTest(scene=scene, total=total):
                self.assertEqual(self.mod.power_delivery.inference_costs(
                    dict(scene_routing_ms=scene, inference_ms=total)), {})
        self.assertEqual(self.mod.power_delivery.inference_costs(dict(scene_routing_ms=0, inference_ms=0)),
                         {"scene_inference_ms": 0, "device_inference_ms": 0})

    async def test_next_turn_waits_for_settlement_then_undo_sees_confirmed_change(self):
        future = await self.provisional()
        self.assertIsNone(self.mw.prepare_read_before_history("1", "room", "next", "恢复", "model"))
        self.mw.prepare_read_before_recall({}, None)
        waiter = asyncio.create_task(self.mw.abefore_agent({}, None))
        replay = asyncio.create_task(self.mw.awrap_model_call(self.req, None))
        await asyncio.sleep(0)
        self.assertFalse(waiter.done())
        self.assertFalse(replay.done())
        self.release.set()
        self.assertTrue(await asyncio.wait_for(future, 2))
        await waiter
        self.assertIn("已处理", (await replay).result[0].content)
        self.assertEqual(len(self.posts), 1)
        events, label = self.history.observed(self.policy, "next", ["m"], {"c" * 64: "吊灯"})
        self.assertEqual((label, events[label][1]["after"]), ("吊灯", True))

    async def pending_single(self):
        app = self.mod
        from delivery_plugin import lamp_review

        with self.history.open_turn() as db:
            lamp_review.lookup(self.policy, "earlier", connection=db)
        self.offer.supports_power_query = True
        self.req.runtime.control = object()
        self.enterContext(patch.object(app, "registered_model", return_value=True))
        self.enterContext(patch.object(app, "_parallel_read", return_value=True))
        self.enterContext(patch.object(app, "_load_binding", return_value=self.policy))
        ticket = app.power_delivery.PowerTurn(self.identity, self.offer, self.cancel, offer_group=Mock())
        app._early_read.slot = (self.req.runtime.control, "m", Future(), Future())
        app._early_read.power_slot = ticket
        ack = await asyncio.wait_for(await self.start(armed=False), 2)
        self.assertEqual(ack.result[0].additional_kwargs, {"office_power_ack_for": "m"})
        self.assertEqual(self.offer.call_args.kwargs, {"allow_queries": True})
        self.assertEqual(self.mw.power.single, self.identity)
        self.assertFalse(ticket.result.done())
        reading = dict(observed_at=datetime.now(timezone.utc).isoformat(), devices=[
            dict(label="传感器", product_type=138, online=True, state={"illuminance_lux": 57})])
        self.read = self.enterContext(patch.object(app, "first_room_read", return_value=(reading, {"action": "delegate"})))
        self.action = dict(target="传感器", action="read_lux", executed=False, observed_at=reading["observed_at"])
        self.decide = self.enterContext(patch.object(app, "score_initial_room", return_value=self.action))
        self.fallback = self.enterContext(patch.object(app, "route", return_value=app.chat_reply("fresh")))
        self.question = SimpleNamespace(runtime=SimpleNamespace(control=object()),
                                        state={"messages": [*self.req.state["messages"], ack.result[0],
                                                            app.HumanMessage(content="现在怎样", id="next")]})
        return ticket.result

    async def follow(self):
        req = self.question
        await self.mw.abefore_agent(req.state, req.runtime)
        await self.mw.abefore_model(req.state, req.runtime)
        answer = await self.mw.awrap_model_call(req, None)
        return answer.result[0]

    async def test_single_read_can_finish_before_readback_and_preserves_undo(self):
        pending = await self.pending_single()
        answer = await asyncio.wait_for(self.follow(), 2)
        self.assertIn("57 勒克斯", answer.content)
        self.assertIn("单独回执", answer.content)
        self.assertTrue(answer.response_metadata["office_room_timing"]["during_power"])
        self.assertFalse(pending.done())
        self.fallback.assert_not_called()
        self.assertEqual(self.history.begin(self.policy, "next", "现在怎样"), "read")
        self.release.set()
        self.assertTrue(await pending)
        self.assertIsNone(self.mw.power.single)
        events, last = self.history.observed(self.policy, "later", ["m", "next"], {"c" * 64: "吊灯"})
        self.assertEqual((last, events[last][1]["after"]), ("吊灯", True))
        self.assertEqual(len(self.posts), 1)

    def dashboard_followup(self, *, scheduled=False):
        app = self.mod
        self.mode = self.enterContext(patch.object(app, "_history_read_mode", return_value="overlap"))
        self.question.model = object()
        factory = SimpleNamespace(get_chat_model=Mock(return_value=self.question.model))
        self.mw.context = SimpleNamespace(model_factory=factory)
        self.question.runtime.stream_writer = Mock()
        if scheduled:
            self.question.state["messages"][-1].additional_kwargs["mosswork_cron_occurrence"] = "x"
        return self.mw.prepare_read_before_history("1", "room", "next", "现在怎样", "home-decision-9b")

    async def early_followup(self):
        close = self.dashboard_followup()
        self.assertTrue(callable(close))
        self.addCleanup(close)
        slot = self.mw._followup
        # Actual worker, parked field response and graph order; no sleep to
        # guess which one ran first.
        self.assertIsNotNone(await asyncio.wrap_future(slot.read))
        self.decide.assert_not_called()
        self.question.runtime.stream_writer.assert_not_called()
        await self.mw.abefore_agent(self.question.state, self.question.runtime)
        self.assertIsNotNone(await asyncio.wrap_future(slot.advice))
        self.decide.assert_called_once()
        self.assertTrue(self.mod._can_prepare(self.policy, "next", reading_during="m"))
        self.assertEqual(len(self.posts), 1)
        return close

    async def test_followup_reads_before_graph_scores_after_history_and_claims_only_on_use(self):
        pending = await self.pending_single()
        try:
            close = await self.early_followup()
            answer = await self.follow()
            self.assertIn("57 勒克斯", answer.content)
            timing = answer.response_metadata["office_room_timing"]
            self.assertTrue(timing["during_power"])
            self.assertIn("followup_read_overlap_ms", timing)
            self.assertIn("followup_score_overlap_ms", timing)
            self.assertFalse(pending.done())
            self.read.assert_called_once()
            self.decide.assert_called_once()
            self.question.runtime.stream_writer.assert_called_once_with(
                {"kind": "device_progress", "stage": "state_read"})
            self.assertEqual(self.history.begin(self.policy, "next", "现在怎样"), "read")
            self.fallback.assert_not_called()
            close()
            self.assertIsNone(self.mw._followup)
        finally:
            self.release.set()
        self.assertTrue(await pending)
        self.assertEqual(len(self.posts), 1)

    async def test_followup_wrong_thread_message_model_and_release_never_reuse(self):
        pending = await self.pending_single()
        try:
            await self.early_followup()
            slot = self.mw._followup
            last = self.question.state["messages"][-1]
            def take(**kw):
                args = dict(request=self.question, identity=self.identity, group=False, policy=self.policy,
                            last=last, text=last.content, timings={})
                return slot.take(**{**args, **kw})
            self.assertIsNone(take(identity=("1", "room", "different")))
            self.assertIsNone(take(group=True))
            self.assertIsNone(take(policy=dict(self.policy, actor="2")))
            self.assertIsNone(take(last=last.model_copy(update={"id": "different"})))
            self.assertIsNone(take(text="换句话"))
            self.assertIsNone(take(request=SimpleNamespace(runtime=SimpleNamespace(control=object()))))
            with patch.object(self.question, "model", object()):
                self.assertIsNone(take())
            self.mode.return_value = False
            self.assertIsNone(take())
            self.mode.return_value = "overlap"
            slot.close()
            self.assertIsNone(take())
            self.question.runtime.stream_writer.assert_not_called()
        finally:
            self.release.set()
        self.assertTrue(await pending)

    async def test_followup_live_history_recheck_supersedes_advice(self):
        pending = await self.pending_single()
        try:
            await self.early_followup()
            self.decide.return_value = dict(self.action, target="吊灯", action="turn_off")
            with patch.object(self.mod, "current_room_history", return_value=({}, "吊灯")):
                called = threading.Event()
                self.decide.side_effect = lambda *a, **kw: (called.set(), self.decide.return_value)[1]
                task = asyncio.create_task(self.follow())
                self.assertTrue(await asyncio.to_thread(called.wait, 2))
                self.assertFalse(task.done())
                self.assertEqual(self.decide.call_count, 2)
                self.fallback.assert_not_called()
                self.assertTrue(self.mod._can_prepare(self.policy, "next", reading_during="m"))
        finally:
            self.release.set()
        self.assertTrue(await pending)
        self.assertEqual((await task).content, "fresh")
        self.assertEqual(len(self.posts), 1)

    async def test_followup_non_query_rolls_forward_only_after_settlement(self):
        pending = await self.pending_single()
        try:
            self.decide.return_value = dict(self.action, target="吊灯", action="turn_off")
            await self.early_followup()
            req = self.question
            result = await asyncio.to_thread(self.mod.read_during_power, req, self.identity,
                                             group=False, followup=self.mw._followup)
            self.assertIsNone(result)
            self.decide.assert_called_once()
            self.assertTrue(self.mod._can_prepare(self.policy, "next", reading_during="m"))
            self.assertFalse(pending.done())
            self.fallback.assert_not_called()
        finally:
            self.release.set()
        self.assertTrue(await pending)
        self.assertEqual(len(self.posts), 1)

    async def test_followup_settled_while_loading_graph_discards_preparation(self):
        pending = await self.pending_single()
        try:
            await self.early_followup()
        finally:
            self.release.set()
        self.assertTrue(await pending)
        reply = await self.follow()
        self.assertEqual(reply.content, "fresh")
        self.fallback.assert_called_once()
        self.question.runtime.stream_writer.assert_not_called()
        self.assertEqual(len(self.posts), 1)

    async def test_followup_scheduled_input_never_scores(self):
        pending = await self.pending_single()
        try:
            close = self.dashboard_followup(scheduled=True)
            self.addCleanup(close)
            self.assertIsNotNone(await asyncio.wrap_future(self.mw._followup.read))
            await self.mw.abefore_agent(self.question.state, self.question.runtime)
            self.assertIsNone(self.mw._followup.advice)
            close()
            self.assertIsNone(self.mw._followup)
            self.decide.assert_not_called()
            self.question.runtime.stream_writer.assert_not_called()
        finally:
            self.release.set()
        self.assertTrue(await pending)

    async def test_prior_write_finishes_while_the_graph_waits_for_a_followup_vote(self):
        """A concurrent read must not claim the turn using pre-settlement history."""
        pending = await self.pending_single()
        scoring = threading.Event()
        release_score, joining = threading.Event(), threading.Event()

        def blocked_score(*args, **kwargs):
            scoring.set()
            self.assertTrue(release_score.wait(4))
            return self.action

        self.decide.side_effect = blocked_score
        self.addCleanup(self.dashboard_followup())
        slot = self.mw._followup
        take_score = slot.scored

        def join_score(*args):
            joining.set()
            return take_score(*args)

        slot.scored = join_score
        task = asyncio.create_task(self.follow())
        try:
            self.assertTrue(await asyncio.to_thread(scoring.wait, 2))
            self.assertTrue(await asyncio.to_thread(joining.wait, 2))
            self.assertFalse(pending.done())
            self.release.set()
            self.assertTrue(await asyncio.wait_for(asyncio.shield(pending), 2))
            self.assertFalse(task.done())
            _, latest = self.history.observed(self.policy, "next", ["m"], {"c" * 64: "吊灯"})
            self.assertEqual(latest, "吊灯")
            self.assertTrue(self.mod._can_prepare(self.policy, "next"))
        finally:
            self.release.set()
            release_score.set()
        reply = await asyncio.wait_for(task, 2)
        self.assertEqual(reply.content, "fresh")
        self.fallback.assert_called_once()
        self.decide.assert_called_once()
        self.read.assert_called_once()
        self.assertTrue(self.mod._can_prepare(self.policy, "next"))
        self.assertEqual(len(self.posts), 1)

    async def test_followup_drain_during_score_discards_read_does_not_claim_or_resubmit(self):
        pending = await self.pending_single()
        resume = threading.Event()
        started = threading.Event()
        control = self.question.runtime.control = SimpleNamespace(drain_requested=False)

        def score(*args, **kwargs):
            started.set()
            self.assertTrue(resume.wait(3))
            return self.action

        self.decide.side_effect = score
        try:
            close = self.dashboard_followup()
            self.addCleanup(close)
            task = asyncio.create_task(self.follow())
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            control.drain_requested = True
            resume.set()
            self.release.set()
            self.assertTrue(await pending)
            reply = await asyncio.wait_for(task, 2)
            self.assertIn("停止", reply.content)
            self.assertTrue(self.mod._can_prepare(self.policy, "next"))
            self.fallback.assert_not_called()
            self.assertEqual(len(self.posts), 1)
        finally:
            resume.set()
            self.release.set()

    async def test_followup_worker_error_does_not_close_the_live_turn(self):
        pending = await self.pending_single()
        try:
            self.read.side_effect = [OSError("lost read"), self.read.return_value]
            close = self.dashboard_followup()
            self.addCleanup(close)
            answer = await self.follow()
            self.assertIn("57 勒克斯", answer.content)
            self.assertNotIn("followup_read_overlap_ms", answer.response_metadata["office_room_timing"])
            self.assertEqual(self.read.call_count, 2)
            self.decide.assert_called_once()
            self.fallback.assert_not_called()
        finally:
            self.release.set()
        self.assertTrue(await pending)

    async def test_stalled_followup_only_shortens_the_background_read(self):
        app = self.mod
        first = app.first_room_read
        self.policy["status"] = dict(host="127.0.0.1", port=18774, service_key="fixture")
        pending = await self.pending_single()
        self.read.side_effect = first
        from delivery_plugin import office_scene_plan

        self.enterContext(patch.object(office_scene_plan, "catalog", return_value={}))
        self.enterContext(patch.object(app, "initial_scene_vote", return_value={"action": "delegate"}))
        early, foreground = Mock(), Mock()
        early.getresponse.side_effect = TimeoutError("late response")
        response = foreground.getresponse.return_value
        response.status = 200
        response.getheader.return_value = None

        def fresh(_):
            body = json.loads(foreground.request.call_args.args[2])
            return json.dumps(dict(request_id=body["request_id"], **self.read.return_value[0])).encode()

        response.read.side_effect = fresh
        try:
            with patch.object(app.http.client, "HTTPConnection", side_effect=[early, foreground]) as socket:
                self.addCleanup(self.dashboard_followup())
                answer = await self.follow()
                self.assertEqual([call.kwargs["timeout"] for call in socket.call_args_list], [.8, 25])
            self.assertIn("57 勒克斯", answer.content)
            self.assertNotIn("late response", answer.content)
            self.assertTrue(early.close.called and foreground.close.called)
            self.assertNotEqual(early.request.call_args.args[2], foreground.request.call_args.args[2])
            timings = answer.response_metadata["office_room_timing"]
            self.assertEqual(timings["followup_probe_timeout"], 1)
            self.assertGreaterEqual(timings["followup_discarded_ms"], 0)
            self.assertNotIn("followup_read_overlap_ms", timings)
            self.assertIn("room_read", timings)
            self.decide.assert_called_once()
            self.fallback.assert_not_called()
            self.assertEqual(len(self.posts), 1)
        finally:
            self.release.set()
        self.assertTrue(await pending)

    async def test_followup_reopens_only_after_authenticated_interruption(self):
        app = self.mod
        first = app.first_room_read
        self.policy["status"] = dict(host="127.0.0.1", port=18774, service_key="fixture")
        pending = await self.pending_single()
        self.read.side_effect = first
        from delivery_plugin import office_scene_plan

        self.enterContext(patch.object(office_scene_plan, "catalog", return_value={}))
        vote = app._SceneVote({"action": "delegate"}, "a" * 32)
        catalog = self.enterContext(patch.object(app, "initial_scene_vote", return_value=vote))
        early, retry = Mock(), Mock()

        def interrupted():
            response = Mock(status=503)
            response.read.return_value = b""
            nonce = json.loads(early.request.call_args.args[2])["request_id"]
            response.getheader.side_effect = {"X-Room-Read-Interrupted": nonce, "Content-Length": "0"}.get
            return response

        early.getresponse.side_effect = interrupted
        response = retry.getresponse.return_value
        response.status = 200
        response.getheader.return_value = None

        def fresh(_):
            body = json.loads(retry.request.call_args.args[2])
            return json.dumps(dict(request_id=body["request_id"], **self.read.return_value[0])).encode()

        response.read.side_effect = fresh
        try:
            with patch.object(app.http.client, "HTTPConnection", side_effect=[early, retry]) as sockets:
                self.addCleanup(self.dashboard_followup())
                answer = await self.follow()
                self.assertEqual([call.kwargs["timeout"] for call in sockets.call_args_list], [.8, .18])
            self.assertEqual(early.request.call_args.args[3]["X-Room-Probe"], "1")
            self.assertNotIn("X-Room-Probe", retry.request.call_args.args[3])
            self.assertNotEqual(early.request.call_args.args[2], retry.request.call_args.args[2])
            self.assertTrue(early.close.called and retry.close.called)
            timing = answer.response_metadata["office_room_timing"]
            self.assertEqual(timing["followup_interrupted"], 1)
            self.assertEqual(timing["followup_recovered"], 1)
            self.assertIn("57 勒克斯", answer.content)
            catalog.assert_called_once()
            self.decide.assert_called_once()
            self.fallback.assert_not_called()
            self.assertEqual(len(self.posts), 1)
        finally:
            self.release.set()
        self.assertTrue(await pending)

    def test_followup_cannot_reopen_an_unmarked_or_mismatched_status_failure(self):
        app = self.mod
        policy = dict(self.policy, status=dict(host="127.0.0.1", port=18774, service_key="test"))
        for code, body, marker, extra in (
            (403, b"", True, {}), (503, b"", False, {}), (503, b"error", True, {}),
            (503, b"", None, {}), (500, b"", True, {}), (503, b"", True, {"Transfer-Encoding": ""}),
            (503, b"", True, {"Transfer-Encoding": "chunked"}), (503, b"", True, {"Content-Length": "0, 0"}),
        ):
            conn = Mock()

            def reply():
                nonce = json.loads(conn.request.call_args.args[2])["request_id"]
                response = Mock(status=code)
                response.read.return_value = body
                headers = {"X-Room-Read-Interrupted": nonce if marker else ("bad" if marker is False else None),
                           "Content-Length": str(len(body)), **extra}
                response.getheader.side_effect = headers.get
                return response

            conn.getresponse.side_effect = reply
            costs = {}
            with patch.object(app.http.client, "HTTPConnection", return_value=conn):
                result = app.read_status(policy, room=True, room_properties=True, timing_out=costs, followup_probe=True)
            self.assertIsInstance(result, str)
            self.assertNotIn("followup_interrupted", costs)
            self.assertTrue(conn.close.called)

    def test_interrupted_preparation_is_scoped_to_one_live_followup(self):
        app = self.mod
        req = SimpleNamespace(model=object())
        vote = app._SceneVote({"action": "delegate"}, "a" * 32)
        for case in ("cancel", "settle", "drain", "group", "other_model", "expired", "changed",
                     "different_action", "legacy", "unknown", "no_registration", "slow", "second_failure"):
            with self.subTest(case=case):
                future = Future()
                ticket = app._FollowupRead(self.policy, self.identity, case == "group", future, "next",
                                           "查一下照度", "home-decision-9b")
                self.addCleanup(ticket.close)
                owner = (req, self.policy)
                fresh = owner
                if case == "other_model":
                    fresh = SimpleNamespace(model=object()), self.policy
                if case == "expired":
                    fresh = None
                if case == "changed":
                    fresh = req, dict(self.policy, actor="changed")
                clock = [10.0]

                def prepare(_req, _policy, _text, costs, server, **kw):
                    self.assertTrue(kw["followup_probe"])
                    costs["room_read"] = 25
                    server["followup_interrupted"] = 1
                    if case == "drain":
                        ticket.control = SimpleNamespace(drain_requested=True)
                    if case == "cancel":
                        ticket.stop.set()
                    if case == "settle":
                        future.set_result(True)
                    if case == "slow":
                        clock[0] += 0.5
                    if case == "different_action":
                        return "lost", app._SceneVote({"action": "run_scene"}, "b" * 32)
                    if case == "legacy":
                        return "lost", {"action": "delegate"}
                    if case == "unknown":
                        return "lost", None
                    return "lost", vote

                with (patch.object(app, "_checked_request", side_effect=[owner, fresh]),
                      patch.object(app, "time", SimpleNamespace(perf_counter=lambda: clock[0])),
                      patch.object(app, "_history_read_mode", side_effect=[True, case != "no_registration"]),
                      patch.object(app, "first_room_read", side_effect=prepare),
                      patch.object(app, "read_status", return_value="still unavailable") as reread):
                    _, pair, times, _, _ = ticket.prepare(None)
                if case == "second_failure":
                    self.assertEqual(pair[0], "still unavailable")
                    self.assertEqual(times["followup_recovered"], 0)
                    reread.assert_called_once_with(self.policy, room=True, room_properties=True,
                                                  followup_probe=True, recovery_probe=True)
                else:
                    self.assertEqual(pair[0], "lost")
                    reread.assert_not_called()
                ticket.close()

    async def test_failed_followup_is_not_misreported_as_a_timeout(self):
        pending = await self.pending_single()
        try:
            self.read.side_effect = [("unavailable", {"action": "delegate"}), self.read.return_value]
            self.addCleanup(self.dashboard_followup())
            answer = await self.follow()
            timing = answer.response_metadata["office_room_timing"]
            self.assertIn("followup_discarded_ms", timing)
            self.assertNotIn("followup_probe_timeout", timing)
            self.assertNotIn("followup_read_overlap_ms", timing)
            self.assertIn("57 勒克斯", answer.content)
            self.decide.assert_called_once()
            self.assertEqual(len(self.posts), 1)
        finally:
            self.release.set()
        self.assertTrue(await pending)

    async def test_followup_expired_sample_cannot_be_published(self):
        pending = await self.pending_single()
        try:
            await self.early_followup()
            slot = self.mw._followup
            last = self.question.state["messages"][-1]
            with patch.object(self.mod, "room_sample_current", return_value=False):
                self.assertIsNone(slot.take(self.question, self.identity, False, self.policy, last, last.content, {}))
            self.question.runtime.stream_writer.assert_not_called()
            self.assertTrue(self.mod._can_prepare(self.policy, "next", reading_during="m"))
        finally:
            self.release.set()
        self.assertTrue(await pending)

    async def conflict(self, failed=False):
        self.disconnect = failed
        pending = await self.pending_single()
        seen = threading.Event()
        def score(*args, **kwargs):
            seen.set()
            return dict(self.action, action="turn_off", target="吊灯")
        self.decide.side_effect = score
        task = asyncio.create_task(self.follow())
        self.assertTrue(await asyncio.to_thread(seen.wait, 2))
        self.assertFalse(task.done())
        self.fallback.assert_not_called()
        self.release.set()
        self.assertIs(await pending, not failed)
        reply = await asyncio.wait_for(task, 2)
        if failed:
            self.assertIn("未发送", reply.content)
            self.fallback.assert_not_called()
        else:
            self.assertEqual(reply.content, "fresh")
            self.fallback.assert_called_once()
        self.assertEqual(len(self.posts), 1)

    async def test_single_conflict_rescores_after_success(self):
        await self.conflict()

    async def test_single_conflict_does_not_write_after_lost_readback(self):
        await self.conflict(failed=True)

    async def test_concurrent_observation_rejects_another_identity_replay_and_stale_result(self):
        pending = await self.pending_single()
        app = self.mod
        observe = app.read_during_power
        req = self.question
        self.assertIsNone(observe(req, ("other", "room", "m"), group=False))
        self.assertIsNone(observe(req, ("1", "room", "next"), group=False))
        self.read.assert_not_called()
        self.action["observed_at"] = "unrelated"
        self.assertIsNone(observe(req, self.identity, group=False))
        self.assertIsNone(self.history.record_read(self.policy, "next", "现在怎样"))
        self.assertEqual(self.history.record_read(self.policy, "next", "现在怎样"), "read")
        with self.assertRaises(ValueError):
            self.history.record_read(self.policy, "next", "换一句")
        self.assertIsNone(observe(req, self.identity, group=False))
        self.read.assert_called_once()
        self.release.set()
        self.assertTrue(await pending)

    async def test_pure_observation_never_inserts_pending(self):
        pending = await self.pending_single()
        with self.history.open_turn() as db, db:
            db.execute("""CREATE TRIGGER guard_pending BEFORE INSERT ON room_power_history
                       WHEN NEW.message='next' AND NEW.status!='read'
                       BEGIN SELECT RAISE(ABORT,'transient overlap'); END""")
        self.assertIsNone(self.history.record_read(self.policy, "next", "现在怎样"))
        self.release.set()
        self.assertTrue(await pending)

    async def test_off(self):
        self.goal = False
        future = await self.provisional()
        self.release.set()
        self.assertTrue(await future)

    async def test_post_ack_disconnect_has_no_retry_or_undo(self):
        self.disconnect = True
        await self.unconfirmed()

    async def test_wrong_message(self):
        self.mutate["message"] = "other"
        await self.unconfirmed()

    async def test_wrong_target(self):
        self.mutate["target_handle"] = "d" * 64
        await self.unconfirmed()

    async def test_wrong_state(self):
        self.mutate["power_after"] = False
        await self.unconfirmed()

    async def test_no_field_confirmation(self):
        self.mutate["gateway_ack"] = False
        await self.unconfirmed()

    async def test_overlap_is_not_a_confirmed_undo(self):
        future = await self.provisional()
        self.history.begin(self.policy, "new", "later")
        self.release.set()
        self.assertFalse(await future)

    async def unconfirmed(self):
        future = await self.provisional()
        self.release.set()
        self.assertFalse(await asyncio.wait_for(future, 2))
        self.assertEqual(self.history.begin(self.policy, "m", "开吊灯"), "boundary")
        self.assertEqual(len(self.posts), 1)

    async def sync_only(self, *, armed=True, offered=False):
        task = await self.start(armed=armed)
        await asyncio.sleep(0.05)
        self.assertFalse(task.done())
        self.release.set()
        reply = (await task).result[0]
        self.assertNotIn("office_power_ack_for", reply.additional_kwargs)
        self.assertEqual(self.offer.call_count, int(offered))
        self.assertEqual(len(self.posts), 1)

    async def test_refused_handoff_still_settles_after_dashboard_is_cancelled(self):
        self.offer.return_value = False
        task = await self.start()
        async with asyncio.timeout(2):
            while not self.offer.called:
                await asyncio.sleep(0.005)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(self.mw.power.busy())
        self.release.set()
        await asyncio.wait_for(self.mw.power.wait(), 2)
        self.assertEqual(self.history.begin(self.policy, "m", "开吊灯"), "power")
        self.assertEqual(len(self.posts), 1)

    async def test_ledger_error_never_promotes_pending_to_confirmed(self):
        self.enterContext(patch.object(self.history, "finish", side_effect=OSError()))
        future = await self.provisional()
        self.release.set()
        self.assertFalse(await asyncio.wait_for(future, 2))
        self.assertEqual(self.history.begin(self.policy, "m", "开吊灯"), "pending")
        self.assertEqual(len(self.posts), 1)

    async def test_absent_host(self):
        await self.sync_only(armed=False)

    async def test_no_positive_header(self):
        self.ack = None
        await self.sync_only()

    async def test_http_error_even_with_header(self):
        self.status = 403
        await self.sync_only()

    async def test_host_declines(self):
        self.offer.return_value = False
        await self.sync_only(offered=True)

    async def test_host_fails(self):
        self.offer.side_effect = ValueError()
        await self.sync_only(offered=True)

    async def test_other_conversation(self):
        self.identity = ("1", "different", "m")
        await self.sync_only()

    async def test_unarmed_or_cancelled(self):
        self.cancel.set()
        await self.sync_only()

    async def test_non_direct(self):
        self.direct = False
        await self.sync_only()

    async def test_restore(self):
        self.restoring = True
        await self.sync_only()

    async def test_real_graph_releases_ack_before_http_body_and_saves_it(self):
        import hashlib

        from langchain.agents import create_agent
        from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
        from langgraph.checkpoint.memory import InMemorySaver

        p = self.mod
        cfg = Path(os.environ["MOSSWORK_LAMP_BINDING"])
        digest = hashlib.sha256(json.dumps(self.policy, sort_keys=True, separators=(",", ":")).encode())
        cfg.with_name("office-lamp-history-read.txt").write_bytes(b"notice-v1 " + digest.hexdigest().encode())
        self.mw.context = SimpleNamespace()
        model = FakeMessagesListChatModel(responses=[])
        graph = create_agent(model, middleware=[self.mw], checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "room", "user": 1, "model": "fixture"}}
        self.enterContext(patch.object(p, "runtime_config", return_value=config))
        close = self.mw.prepare_read_before_history("1", "room", "m", "开吊灯", "fixture")
        self.addCleanup(close)
        self.assertTrue(close.supports_power_receipt)
        self.assertTrue(close.bind_read_notice(Mock(return_value=True)))
        self.assertTrue(close.arm_read_notice(self.cancel, offer_power=self.offer))
        reply = await asyncio.wait_for(graph.ainvoke(self.req.state, config), 3)
        self.assertEqual(reply["messages"][-1].additional_kwargs["office_power_ack_for"], "m")
        state = (await graph.aget_state(config)).values["messages"]
        self.assertEqual(state[-2].id, "m")
        self.assertEqual(state[-1].additional_kwargs.get("office_power_ack_for"), "m")
        self.assertEqual(state[-1].content, "网关已收到打开「吊灯」的指令。灯态以读回结果为准。")
        self.assertNotIn("已核实", state[-1].content)
        self.assertTrue(self.mw.power.busy())
        self.release.set()
        self.assertTrue(await asyncio.wait_for(self.offer.call_args.args[-1], 2))
        self.assertEqual(self.posts, [("/absolute-lamp-turn", "1", "m")])
