"""Synthetic room, real plugin and journal. No production approvals or hardware."""

import asyncio
import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("moss_harness"), "requires the MossWork runtime")
class RepeatPowerTests(unittest.TestCase):
    def setUp(self):
        src = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
        spec = importlib.util.spec_from_file_location("group_repeat_test", src,
                                                     submodule_search_locations=[str(src.parent)])
        self.app = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: self.app}))
        spec.loader.exec_module(self.app)
        from group_repeat_test import lamp_review, room_batch

        self.batch = room_batch
        self.review = lamp_review
        self.enterContext(patch.object(lamp_review, "interactive", return_value=True))
        self.card = self.enterContext(patch.object(lamp_review, "ask_for_confirmation", return_value=False))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.binding = root / "binding.json"
        self.file = root / "office-lamp-repeats.json"
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=str(root), MOSSWORK_LAMP_BINDING=str(self.binding)))
        self.policy = dict(actor="employee", thread="room", room_advice=True, room_batch_control=True,
                           room_named_lamp_control=True, web_score_key_file="fixture", port=18770, host="127.0.0.1")
        self.binding.write_text(json.dumps(self.policy))
        self.names = ["壁灯1", "壁灯2", "吊灯"]
        self.rows = [dict(label=n, display_name=n, online=True, product_type=3, state={"power": False})
                     for n in self.names]
        self.handles = {n: str(i) * 64 for i, n in enumerate(self.names)}
        self.room = dict(devices=self.rows, observed_at=datetime.now(UTC).isoformat(), absolute_lamp_power=True,
                         group_lamp_power=True, lamp_bindings={n: dict(bound=True, target_handle=h)
                                                             for n, h in self.handles.items()})
        self.raw = "  劳驾把壁灯都点亮。  "
        self.plan = dict(text=self.raw, members=[dict(label=n, name=n) for n in self.names[:2]],
                         lamp_handles={n: self.handles[n] for n in self.names[:2]}, group="全部壁灯",
                         action="turn_on", room_history=True, decision_source="room", room_model_format="scenes/lamp_goals")
        self.advice = dict(target="group", action="turn_on", group="全部壁灯", members=self.names[:2],
                           mode="advice", model="home-decision-9b", executed=False, inference_ms=349,
                           observed_at=self.room["observed_at"])
        self.key = room_batch.repeat_key(self.policy, self.plan, self.room)
        self.file.write_text(json.dumps([self.key]))
        self.request = SimpleNamespace(model=Mock(model_name="home-decision-9b",
                                                  openai_api_base="http://127.0.0.1:18769/v1"))
        self.initial = Mock(return_value=(self.room, dict(action="delegate", inference_ms=117)))
        self.score = Mock(return_value=self.advice)
        self.packet = Mock(side_effect=self.dispatch)
        self.real_dispatch = self.app.dispatch_lamp_group
        self.final = Mock(side_effect=self.readback)
        self.second = Mock(side_effect=AssertionError("unexpected second score"))
        self.enterContext(patch.multiple(self.app, first_room_read=self.initial, score_initial_room=self.score,
                                         score_room=self.second, read_status=self.final, dispatch_lamp_group=self.packet,
                                         current_room_history=Mock(return_value=({}, None)),
                                         room_capability_context=Mock(return_value={})))

    def dispatch(self, policy, code, raw, members, score):
        self.assertEqual(raw, self.raw)
        self.assertEqual(score, self.advice)
        self.assertEqual([m["name"] for m in members], self.names[:2])
        return [dict(message=m["message"], status="power_observed", gateway_ack=True, executed=True) for m in members]

    def readback(self, policy, **kwargs):
        copy = deepcopy(self.room)
        for row in copy["devices"][:2]:
            row["state"]["power"] = True
        copy["observed_at"] = datetime.now(UTC).isoformat()
        return copy

    def run_turn(self, message="fresh", raw=None):
        return self.app.route_room(self.request, self.policy, raw or self.raw, message, []).result[0]

    def test_one_live_score_one_packet_independent_read_and_no_replay(self):
        reply = self.run_turn()
        meta = reply.response_metadata
        self.assertIn("含模型推理 349 毫秒", reply.content)
        self.assertIn(str(meta["office_room_timing"]["total_ms"]), reply.content)
        self.assertEqual(meta["office_batch_readback"]["status"], "verified", reply.content)
        self.assertEqual(meta["office_batch_timing"]["verified_writes"], 2)
        self.assertTrue(meta["office_batch_timing"]["same_turn_group"])
        self.assertNotIn("room_score_ms", meta["office_batch_timing"])
        self.assertEqual(meta["office_batch_score"]["inference_ms"], 349)
        self.assertEqual(meta["office_batch_score"]["observed_at"], self.room["observed_at"])
        self.run_turn()
        self.initial.assert_called_once()
        self.score.assert_called_once()
        self.assertEqual(self.score.call_args.args[2], self.raw)
        self.card.assert_not_called()
        self.packet.assert_called_once()
        self.final.assert_called_once()
        self.second.assert_not_called()

    def http_turn(self, *, header="1", lost=False, broken_writer=False, baseline=None, stream=None, body_gate=None):
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic-office-group-scoring-key")
        self.policy.update(web_score_key_file=str(key), service_key="synthetic")
        if baseline:
            scenes = [dict(id="test", name="办公室", description="测试", steps=[], revision="c" * 64)]
            self.policy.update(registered_scenes=scenes, scene_booking=True, room_property_receipts=True,
                               property_control=True, property_web_score_key_file=str(key), lamp_kelvin_choices=[3000])
            digest = hashlib.sha256(json.dumps(self.policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            self.binding.with_name("office-lamp-identity.txt").write_bytes(f"udp-v1 {digest}".encode())
            suffix = digest if baseline == "enabled" else "other"
            self.binding.with_name("office-lamp-group-baseline.txt").write_bytes(f"group-baseline-v1 {suffix}".encode())
            for i, row in enumerate(self.rows):
                row["state"].update(brightness_percent=60+i, color_temperature_kelvin=3000+100*i)
        self.binding.write_text(json.dumps(self.policy))
        self.file.write_text(json.dumps([self.batch.repeat_key(self.policy, self.plan, self.room)]))
        self.packet.side_effect = self.real_dispatch
        events = []

        def progress(event):
            if event == {"kind": "device_progress", "stage": "group_partial"}:
                events.append("partial")
                if broken_writer:
                    raise BrokenPipeError
            if event == {"kind": "device_progress", "stage": "power_ack"}:
                events.append("ack")
                if broken_writer:
                    raise BrokenPipeError

        self.request.runtime = SimpleNamespace(stream_writer=progress)
        with patch.object(self.app.http.client, "HTTPConnection") as connect:
            conn = connect.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.getheader.side_effect = lambda name: header if name == "X-Office-Power-Ack" else None

            def read(size):
                events.append("body")
                if body_gate is not None:
                    body_gate[0].set()
                    if not body_gate[1].wait(8):
                        raise AssertionError("missing test release")
                if lost:
                    raise ConnectionResetError
                body = json.loads(conn.request.call_args.args[2])
                rows = [dict(message=m["message"], lamp_name=m["name"], target_handle=m["handle"],
                             environment="fixture", requested_power=True, model_action="turn_on",
                             gateway_ack=True, power_after=True, executed=True, status="power_observed")
                        for m in body["advice"]["members"]]
                return json.dumps(dict(message=body["message"], status="verified", members=rows,
                                       packet_acknowledged=True)).encode()

            response.read.side_effect = read
            if stream is not None:
                headers = {"X-Office-Power-Ack": header, "Content-Type": "application/x-ndjson"}
                response.getheader.side_effect = headers.get
                pending = list(stream)

                def line(size):
                    self.assertEqual(size, 16385)
                    if pending:
                        return pending.pop(0)
                    return read(size) + b"\n"

                response.readline.side_effect = line
                response.read.side_effect = lambda size: b""
            meta = self.run_turn().response_metadata
            conn.request.assert_called_once()
            self.sent = json.loads(conn.request.call_args.args[2])
            self.assertEqual(conn.request.call_args.args[3]["X-Office-Observe-Power"], "1")
            conn.close.assert_called_once()
        return events, meta

    async def delayed_group(self, case, *, early=False):
        app = self.app
        mw = app.LampTurn()
        offer = Mock(return_value=case != "declined")
        offer_one = Mock()
        turn = app.power_delivery.PowerTurn(("employee", "room", "fresh"), offer_one, asyncio.Event(),
                                           offer_group=offer if case != "legacy" else None)
        entered, resume = threading.Event(), threading.Event()
        outcome = {}
        if case == "changed":
            def changed(policy, **kwargs):
                room = self.readback(policy, **kwargs)
                room["devices"][-1]["state"]["power"] = True
                return room
            self.final.side_effect = changed

        def run(request, context):
            outcome["events"], outcome["meta"] = self.http_turn(
                baseline="enabled", lost=case == "lost", body_gate=(entered, resume),
                header="0" if case == "negative" else "1")
            return "full response"

        task = asyncio.create_task(mw.power.route(turn, run, self.request, None))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 5), task.exception() if task.done() else None)
            self.assertTrue(mw.power.busy())
            offer_one.assert_not_called()
            if case in ("negative", "legacy", "declined"):
                await asyncio.sleep(0)
                self.assertFalse(task.done())
                resume.set()
                self.assertEqual(await task, "full response")
                self.assertIsNone(mw.power.group)
                return
            answer = (await asyncio.wait_for(task, 1)).result[0]
            self.assertEqual(answer.additional_kwargs, {"office_group_ack_for": "fresh"})
            self.assertIn("壁灯1、壁灯2", answer.content)
            self.assertNotIn("已核实", answer.content)
            self.assertFalse(turn.result.done())
            self.assertEqual(mw.power.group, turn.identity)
            offer.assert_called_once_with("fresh", ("壁灯1", "壁灯2"), True, 2, turn.result)
            if case == "ledger":
                from group_repeat_test import room_power_history
                self.enterContext(patch.object(room_power_history, "finish", return_value=False))
            next_task = None
            if case in ("read", "opposite", "lost"):
                req = SimpleNamespace(model=self.request.model, runtime=SimpleNamespace(control=object()),
                                      state={"messages": [app.HumanMessage(content="现在怎样", id="next")]})
                self.enterContext(patch.object(app, "runtime_config", return_value={
                    "configurable": {"user": "employee", "thread_id": "room"}}))
                probe = threading.Event()
                def score(*args, **kwargs):
                    probe.set()
                    return dict(target="壁灯1", action="read" if case == "read" else "turn_off", executed=False,
                                observed_at=self.room["observed_at"], inference_ms=5)
                self.score.side_effect = score
                def dispatch_once(*args):
                    self.assertTrue(resume.is_set())
                    self.assertFalse(mw.power.busy())
                    return app.chat_reply("fresh route")
                original = self.enterContext(patch.object(app, "route", side_effect=dispatch_once))
                if early:
                    self.enterContext(patch.object(app, "_history_read_mode", return_value="overlap"))
                    mw.context = SimpleNamespace(model_factory=SimpleNamespace(
                        get_chat_model=Mock(return_value=req.model)))
                    close = mw.prepare_read_before_history(
                        "employee", "room", "next", "现在怎样", "home-decision-9b")
                    self.assertTrue(callable(close))
                    self.addCleanup(close)
                await mw.abefore_agent(req.state, req.runtime)
                if early:
                    self.assertIsNotNone(await asyncio.wrap_future(mw._followup.advice))
                await mw.abefore_model(req.state, req.runtime)
                next_task = asyncio.create_task(mw.awrap_model_call(req, None))
                self.assertTrue(await asyncio.to_thread(probe.wait, 2))
                if case == "read":
                    query = (await asyncio.wait_for(next_task, 1)).result[0]
                    self.assertIn("壁灯1", query.content)
                    self.assertIn("网关读取时间", query.content)
                    self.assertTrue(query.response_metadata["office_room_timing"]["during_group"])
                    if early:
                        self.assertIn("followup_score_overlap_ms", query.response_metadata["office_room_timing"])
                    self.assertFalse(turn.result.done())
                else:
                    self.assertFalse(next_task.done())
                original.assert_not_called()
            resume.set()
            final = await asyncio.wait_for(turn.result, 2)
            if case == "ledger":
                self.assertIsNone(final)
            elif case == "changed":
                self.assertEqual(final[:4], (False, 2, 2, 1))
            elif case == "lost":
                self.assertFalse(final[0])
                self.assertIn("未发送", (await next_task).result[0].content)
                original.assert_not_called()
            else:
                self.assertEqual(final[:4], (True, 2, 2, 0))
                self.assertEqual(final[4]["office_room_timing"]["room_model_inference_ms"], 349)
                self.assertIn("group_dispatch_to_ack_ms", final[4]["office_batch_timing"])
                if case == "opposite":
                    self.assertEqual((await next_task).result[0].content, "fresh route")
                    original.assert_called_once()
            self.assertFalse(mw.power.busy())
            self.assertEqual(self.packet.call_count, 1)
            self.final.assert_called_once()
        finally:
            resume.set()
            await mw.power.wait()

    def test_group_accepted_then_read_without_waiting(self):
        asyncio.run(self.delayed_group("read"))

    def test_group_early_followup_only_reuses_a_read(self):
        asyncio.run(self.delayed_group("read", early=True))

    def test_group_early_followup_awaits_fresh_write_decision(self):
        asyncio.run(self.delayed_group("opposite", early=True))

    def test_group_conflict_waits_for_a_fresh_route(self):
        asyncio.run(self.delayed_group("opposite"))

    def test_group_unclear_result_blocks_immediate_opposite(self):
        asyncio.run(self.delayed_group("lost"))

    def test_group_retained_change_not_verified(self):
        asyncio.run(self.delayed_group("changed"))

    def test_group_history_failure_not_verified(self):
        asyncio.run(self.delayed_group("ledger"))

    def test_group_without_positive_ack_waits(self):
        asyncio.run(self.delayed_group("negative"))

    def test_group_host_decline_waits(self):
        asyncio.run(self.delayed_group("declined"))

    def test_group_unmodified_host_waits(self):
        asyncio.run(self.delayed_group("legacy"))

    def test_repeat_uses_signed_input_only_for_this_registration(self):
        from group_repeat_test.lamp_score_receipt import request_digest, verify_group_baseline

        events, meta = self.http_turn(baseline="enabled")
        self.assertEqual(events, ["ack", "body"])
        self.assertEqual(meta["office_batch_readback"]["status"], "verified")
        self.assertEqual(self.sent["group_baseline"][0]["observed_at"], self.room["observed_at"])
        states = verify_group_baseline(self.policy["web_score_key_file"],
                                       request_digest("employee", "room", self.sent["message"], self.raw),
                                       self.sent["advice"], self.sent["group_baseline"])
        self.assertEqual(states, [dict(brightness=60, kelvin=3000), dict(brightness=61, kelvin=3100)])
        self.initial.assert_called_once()
        self.final.assert_called_once()
        self.card.assert_not_called()

    def test_live_observation_does_not_replace_final_receipts(self):
        events, meta = self.http_turn(stream=[b'{"stage":"group_partial"}\n'], baseline="enabled")
        self.assertEqual(events, ["ack", "partial", "body"])
        timing = meta["office_batch_timing"]
        self.assertLessEqual(timing["group_ack_ms"], timing["group_partial_ms"])
        self.assertLessEqual(timing["group_partial_ms"], timing["total_ms"])
        self.assertEqual(timing["verified_writes"], 2)
        self.assertEqual(meta["office_batch_readback"]["status"], "verified")
        self.final.assert_called_once()

    def test_no_partial_frame_for_simultaneous_completion(self):
        events, meta = self.http_turn(stream=[])
        self.assertEqual(events, ["ack", "body"])
        self.assertNotIn("group_partial_ms", meta["office_batch_timing"])
        self.assertEqual(meta["office_batch_readback"]["status"], "verified")

    def test_partial_then_missing_final_never_retries(self):
        events, meta = self.http_turn(stream=[b'{"stage":"group_partial"}\n'], lost=True)
        self.assertEqual(events, ["ack", "partial", "body"])
        self.assertEqual(meta["office_batch_timing"]["verified_writes"], 0)
        self.assertEqual(meta["office_batch_readback"]["status"], "pending_reconciliation")
        self.run_turn()
        self.packet.assert_called_once()

    def test_duplicate_partial_frame_is_not_a_receipt(self):
        events, meta = self.http_turn(stream=[b'{"stage":"group_partial"}\n'] * 2)
        self.assertEqual(events, ["ack", "partial"])
        self.assertEqual(meta["office_batch_timing"]["verified_writes"], 0)
        self.assertEqual(meta["office_batch_readback"]["status"], "pending_reconciliation")
        self.packet.assert_called_once()

    def test_disconnected_progress_keeps_final_read(self):
        events, meta = self.http_turn(stream=[b'{"stage":"group_partial"}\n'], broken_writer=True)
        self.assertEqual(events, ["ack", "partial", "body"])
        self.assertEqual(meta["office_batch_readback"]["status"], "verified")
        self.final.assert_called_once()

    def test_other_installation_keeps_the_original_double_read(self):
        self.http_turn(baseline="other")
        self.assertNotIn("group_baseline", self.sent)

    def test_packet_ack_progress_precedes_body_and_final_read(self):
        events, meta = self.http_turn()
        self.assertEqual(events, ["ack", "body"])
        timing = meta["office_batch_timing"]
        self.assertLessEqual(timing["group_dispatch_to_ack_ms"], timing["group_dispatch_ms"])
        self.assertLessEqual(timing["group_ack_ms"], timing["total_ms"])
        self.assertEqual(timing["verified_writes"], 2)
        self.final.assert_called_once()

    def test_old_service_without_header_does_not_generate_progress(self):
        events, meta = self.http_turn(header=None)
        self.assertEqual(events, ["body"])
        self.assertNotIn("group_ack_ms", meta["office_batch_timing"])
        self.assertEqual(meta["office_batch_timing"]["verified_writes"], 2)

    def test_packet_ack_without_final_receipts_does_not_claim_execution(self):
        events, meta = self.http_turn(lost=True)
        self.assertEqual(events, ["ack", "body"])
        self.assertEqual(meta["office_batch_timing"]["verified_writes"], 0)
        self.assertEqual(meta["office_batch_readback"]["status"], "pending_reconciliation")
        self.run_turn()
        self.packet.assert_called_once()

    def test_broken_progress_consumer_does_not_interrupt_final_read(self):
        events, meta = self.http_turn(broken_writer=True)
        self.assertEqual(events, ["ack", "body"])
        self.assertEqual(meta["office_batch_timing"]["verified_writes"], 2)
        self.final.assert_called_once()

    def test_agent_wait_and_graph_gap_belong_to_one_message_and_control(self):
        app = self.app
        plugin = app.LampTurn()
        control = object()
        runtime = SimpleNamespace(control=control)
        state = {"messages": [app.HumanMessage(content=self.raw, id="a")]}
        request = SimpleNamespace(runtime=runtime, messages=state["messages"])

        def response(*_):
            reply = app.chat_reply("ok")
            reply.result[0].response_metadata["office_room_timing"] = {"total_ms": 9}
            return reply

        async def check():
            with patch.object(app, "route", response), patch.object(app, "_early_read") as early:
                early.power_ticket.return_value = None
                await plugin.abefore_agent(state, runtime)
                self.assertIsNone(plugin._hook_mark((id(control), "b"), 0, consume=True))
                self.assertIsNone(plugin._hook_mark((id(object()), "a"), 0, consume=True))
                await plugin.abefore_model(state, runtime)
                reply = await plugin.awrap_model_call(request, None)
                metrics = reply.result[0].response_metadata["office_room_timing"]
                self.assertEqual(metrics["total_ms"], 9)
                for name in ("agent_hook_total_ms", "agent_read_start_ms", "agent_power_wait_ms",
                             "agent_idle_cancel_ms", "agent_to_before_model_ms", "agent_to_wrapper_ms"):
                    self.assertGreaterEqual(metrics[name], 0)
                self.assertGreaterEqual(metrics["agent_to_wrapper_ms"], metrics["agent_to_before_model_ms"])
                replay = await plugin.awrap_model_call(request, None)
                self.assertEqual(replay.result[0].response_metadata["office_room_timing"], {"total_ms": 9})

        asyncio.run(check())

    def test_different_words_approval_or_membership_do_not_override_review(self):
        self.run_turn(raw=self.raw + "再加吊灯")
        self.run_turn("cron:occurrence")
        self.file.write_text("[]")
        self.run_turn("unregistered")
        self.file.write_text(json.dumps([self.key]))
        self.room["lamp_bindings"]["吊灯"]["target_handle"] = "e" * 64
        self.run_turn("other-lamp-replaced")
        self.room["lamp_bindings"]["壁灯1"]["target_handle"] = "f" * 64
        self.run_turn("replaced")
        self.assertEqual(self.score.call_count, 5)
        self.assertEqual(self.card.call_count, 5)
        self.packet.assert_not_called()

    def test_pending_offer_is_never_upgraded(self):
        offer = {"batch": self.plan, "raw_digest": self.review.raw_digest(self.raw)}
        self.review.lookup(self.policy, "fresh", offer=offer)
        repeat = self.batch.approved_repeat(self.policy, "fresh", self.plan, self.room, self.advice)
        self.assertIsNotNone(repeat)
        self.assertIsNone(self.review.lookup(self.policy, "fresh", offer=offer, repeat=repeat))
        self.run_turn()
        self.card.assert_called_once()
        self.packet.assert_not_called()

    def test_operator_must_pin_existing_manual_verified_operation(self):
        from office_repeat_approval import derive_key

        words = hashlib.sha256(self.raw.encode()).hexdigest()
        offer = {"batch": self.plan, "raw_digest": words}
        self.review.lookup(self.policy, "manual", offer=offer)
        reviews = self.enterContext(closing(sqlite3.connect(self.review._database())))
        batches = self.enterContext(closing(self.batch.database()))
        code = self.batch.start_confirmed(batches, self.policy, "manual", self.plan)
        args = dict(action="turn_on", text_digest=words, names=self.names[:2])

        def derive(**changes):
            return derive_key(self.batch, self.policy, self.room, reviews, batches, "manual", **{**args, **changes})

        with self.assertRaises(ValueError):
            derive()
        final = dict(self.plan, final_readback=dict(status="verified", at_goal=2, verified_writes=2,
                                                    targets=2, retained_lamps_changed=0))
        with batches:
            batches.execute("UPDATE batches SET state='complete',plan=? WHERE code=?", (json.dumps(final), code))
        with self.assertRaises(ValueError):
            derive()
        with reviews:
            reviews.execute("UPDATE reviews SET status='claimed'")
        self.assertEqual(derive(), self.key)
        for diff in [dict(action="turn_off"), dict(text_digest="a" * 64), dict(names=self.names)]:
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                derive(**diff)
        with reviews:
            reviews.execute("UPDATE reviews SET offer=?", (json.dumps(dict(offer, repeat_approval=self.key)),))
        with self.assertRaises(ValueError):
            derive()

    def test_off_and_changed_state_in_final_read(self):
        self.raw = "帮忙熄灭这组壁灯"
        self.plan.update(action="turn_off", text=self.raw)
        self.advice.update(action="turn_off")
        for row in self.rows[:2]:
            row["state"]["power"] = True
        self.file.write_text(json.dumps([self.batch.repeat_key(self.policy, self.plan, self.room)]))
        # Even two claimed write receipts cannot turn an independent mismatch into verification.
        reply = self.run_turn()
        self.packet.assert_called_once()
        self.assertEqual(reply.response_metadata["office_batch_readback"]["status"], "mismatch")
        self.assertEqual(reply.response_metadata["office_batch_readback"]["at_goal"], 0)

    def test_changed_binding_or_shutdown_blocks_delivery(self):
        self.binding.write_text(json.dumps({**self.policy, "thread": "someone-else"}))
        self.run_turn("changed")
        self.card.assert_called_once()
        self.binding.write_text(json.dumps(self.policy))
        self.request.runtime = SimpleNamespace(control=SimpleNamespace(drain_requested=True))
        self.assertIn("整批未发送", self.run_turn().content)
        self.packet.assert_not_called()
        self.second.assert_not_called()

    def test_recheck_withdrawal_between_claim_and_send(self):
        original = self.batch.start_confirmed

        def withdraw(*args):
            code = original(*args)
            self.file.write_text("[]")
            return code

        with patch.object(self.batch, "start_confirmed", side_effect=withdraw):
            self.assertIn("整批未发送", self.run_turn().content)
        self.packet.assert_not_called()
        self.card.assert_not_called()

    def test_uncertain_result_never_resends_or_claims_a_write(self):
        self.packet.side_effect = self.batch.LampGroupPending("unknown")
        meta = self.run_turn().response_metadata
        self.assertEqual(meta["office_batch_readback"]["status"], "pending_reconciliation")
        self.assertEqual(meta["office_batch_timing"]["verified_writes"], 0)
        self.run_turn()
        self.packet.assert_called_once()

    def test_ineligible_snapshot_and_changed_model_output(self):
        for diff in [dict(action="turn_off"), dict(executed=True), dict(group="全部灯具"),
                     dict(members=self.names), dict(observed_at="stale"), dict(model="other")]:
            with self.subTest(diff=diff):
                self.assertIsNone(self.batch.approved_repeat(self.policy, "item", self.plan, self.room,
                                                             {**self.advice, **diff}))
        self.rows[0]["state"]["power"] = True
        self.run_turn("one-difference")
        self.rows[0]["state"]["power"] = False
        self.room["observed_at"] = self.advice["observed_at"] = (datetime.now(UTC) - timedelta(seconds=3)).isoformat()
        self.run_turn("stale")
        self.file.write_bytes(b"[" * 4097)
        self.run_turn("invalid")
        self.assertEqual(self.card.call_count, 3)
        self.packet.assert_not_called()
