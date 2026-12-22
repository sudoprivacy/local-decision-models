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
               "room_ready_ms": 385, "scene_ready_ms": 201, "room_wait_ms": 113}
        timing = {**gap, "score_before_graph": 1, "room_model": 420, "early_history_score": True,
                  "graph_identity_lead_ms": 113, "control_to_ack": -2, "content": "private", "room_read": 300000}
        def signal(*args):
            p.power_delivery.acknowledge(self.policy, "m", "吊灯", "bound", True, timings=timing)
        turn.run(signal, None, None)
        timing.update(room_model=12345)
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
