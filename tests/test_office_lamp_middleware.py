"""Transport regressions for the MossWork plug-in, run in its deployed runtime."""

import hashlib
import importlib.util
import json
import os
import secrets
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def purpose_receipt(purpose, operation):
    return dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=2,
                purpose=purpose, operation=operation)


def legacy_batch(db, policy, source, raw, decision, targets):
    """Seed a pending proposal exactly as released 0.8.23 stored it."""
    code = secrets.token_hex(8)
    plan = dict(text=raw, action=decision["action"], group=decision["group"], members=targets)
    with db:
        db.execute("INSERT INTO batches VALUES (?,?,?,?,?,?,?)",
                   (code, policy["actor"], policy["thread"], source, time.time(), json.dumps(plan), "pending"))
    return code, plan


@unittest.skipUnless(importlib.util.find_spec("moss_harness"), "requires the MossWork runtime")
class OfficeLampMiddlewareTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
        spec = importlib.util.spec_from_file_location("office_middleware_test", source,
                                                      submodule_search_locations=[str(source.parent)])
        plugin = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: plugin}))
        spec.loader.exec_module(plugin)
        self.route = plugin.route
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.binding = Path(folder.name) / "binding.json"
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": folder.name}))
        self.enterContext(patch.dict(os.environ, {"MOSSWORK_LAMP_BINDING": str(self.binding)}))
        cfg = {"configurable": {"thread_id": "test-thread", "user": "test-user"}}
        self.enterContext(patch.dict(self.route.__globals__, {"runtime_config": lambda _: cfg}))

    def test_adjustment_help_uses_only_the_selected_online_device_state(self):
        help_text = self.route.__globals__["adjustment_help"]
        lamp = dict(product_type=3, label="light", display_name="壁灯", online=True,
                    state={"brightness_percent": 55})
        self.assertIn("壁灯当前亮度为 55%", help_text(lamp, "dim"))
        self.assertNotIn("55%", help_text({**lamp, "online": False}, "dim"))
        curtain = dict(product_type=6, label="窗帘1", online=True, state={"position_percent": 0})
        self.assertIn("窗帘1当前停在 0%", help_text(curtain, "position"))

    def test_room_contact_binds_raw_utterance_channel_and_fresh_state(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock

        g = self.route.__globals__
        raw = "  让二号接点通一下。 "
        row = dict(label="双路继电器1", product_type=7, online=True, state={"channel_power": {"1": True, "2": False}})
        sample = dict(observed_at=datetime.now(UTC).isoformat(), devices=[row])
        result = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=20,
                      target=row["label"], action="close_contact", room_contact={"channel": 2, "before": False, "goal": True})
        policy = {"channel_control": True}
        send = Mock(return_value="ok")
        with patch.dict(g, request_channel_change=send):
            g["execute_room_contact"](policy, "m", raw, sample, row, result)
            args = send.call_args.args
            self.assertEqual(args[:6], (policy, "m", raw, row["label"], 2, True))
            self.assertIs(args[6]["goal_closed"], True)
            self.assertIs(args[6]["contact_closed"], False)
            send.reset_mock()
            for changed in ({"channel": True}, {"channel": 1}, {"channel": 3}, {"before": 0}, {"goal": False}):
                decision = {**result, "room_contact": {**result["room_contact"], **changed}}
                g["execute_room_contact"](policy, "m", raw, sample, row, decision)
            g["execute_room_contact"](policy, "m", raw, {**sample, "observed_at": "2020-01-01T00:00:00Z"}, row, result)
            g["execute_room_contact"]({}, "m", raw, sample, row, result)
            send.assert_not_called()

    def test_room_motor_uses_a_single_scored_target_and_does_not_fall_back_to_text(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock

        g = self.route.__globals__
        run = g["execute_room_curtain"]
        row = dict(product_type=6, label="motor", online=True,
                   state=dict(position_percent=10, target_position_percent=10, travel_calibrated=True))
        snapshot = dict(devices=[row], observed_at=datetime.now(UTC).isoformat())
        signing_key = self.binding.parent / "curtain.key"
        signing_key.write_bytes(b"x" * 40)
        policy = dict(curtain_control=True, actor="u", thread="t", curtain_positions=[0, 5, 10],
                      curtain_web_score_key_file=str(signing_key), curtain_policy_sha256="d" * 64)
        decision = dict(mode="advice", executed=False, inference_ms=42, model="home-decision-9b",
                        target="motor", action="position", curtain_position=dict(before=10, goal=5))
        raw = "将帘子停在二十分之一处。"
        call = Mock()
        with patch.dict(g, request_curtain_position=call):
            run(policy, "msg", raw, snapshot, row, decision)
            args, kwargs = call.call_args
            self.assertEqual(args[:4], (policy, "msg", raw, 5))
            self.assertEqual(args[4]["target_label"], "motor")
            self.assertEqual(kwargs, {"room_score": True})
            call.reset_mock()
            for pair in ({"before": 12, "goal": 5}, {"before": 10, "goal": 105}, {"before": 10, "goal": False},
                         {"before": 10, "goal": 25}, {"before": 10, "goal": 10}, {}):
                run(policy, "msg", raw, snapshot, row, {**decision, "curtain_position": pair})
            run(policy, "msg", raw, {**snapshot, "devices": [row, row]}, row, decision)
            call.assert_not_called()

    def turn(self, port):
        from langchain_core.messages import HumanMessage

        self.binding.write_text(
            json.dumps(
                dict(actor="test-user", thread="test-thread", host="127.0.0.1", port=port, service_key="test")
            ),
            encoding="utf-8",
        )
        request = SimpleNamespace(
            state={"messages": [HumanMessage(content="打开办公室演示灯", id="test-turn")]}
        )
        with patch.dict(self.route.__globals__, scoped_advice=lambda *_: purpose_receipt("operate", "primary_on")):
            return self.route(request).result[0].content

    def test_room_history_uses_confirmed_transitions_from_this_employee_and_thread(self):
        from importlib import import_module

        log = import_module("office_middleware_test.room_power_history")
        scope = dict(actor="test-user", thread="test-thread")
        labels = {"fixture-a": "lamp A", "fixture-b": "lamp B"}
        log.begin(scope, "a", "turn A off")
        log.finish(scope, "a", ("power", "fixture-a", True, False))
        self.assertEqual(log.begin(scope, "a", "turn A off"), "power")
        with self.assertRaises(ValueError):
            log.begin(scope, "a", "turn B off")
        log.begin(scope, "q", "read A")
        log.finish(scope, "q", "read")
        self.assertEqual(log.begin(scope, "q", "read A"), "read")
        log.begin(scope, "b", "turn B on")
        log.finish(scope, "b", ("power", "fixture-b", False, True))
        log.begin(scope, "next", "undo B")
        turns = ("a", "q", "b")
        rows, latest = log.observed(scope, "next", turns, labels)
        self.assertEqual(latest, "lamp B")
        self.assertEqual(rows["lamp A"], ("a", dict(label="lamp A", before=True, after=False)))
        for foreign in (dict(scope, actor="other"), dict(scope, thread="other")):
            self.assertEqual(log.observed(foreign, "next", turns, labels), ({}, None))
        self.assertEqual(log.observed(scope, "next", ("a",), labels), ({}, None))
        log.finish(scope, "next", ("restored", "fixture-b", True, False))
        rows, latest = log.observed(scope, "again", (*turns, "next"), labels)
        self.assertEqual(set(rows), {"lamp A"})
        self.assertIsNone(latest)
        log.begin(scope, "unfinished", "do something")
        self.assertEqual(log.observed(scope, "again", (*turns, "next"), labels), ({}, None))

    def test_room_history_will_not_infer_order_of_overlapping_writes(self):
        from importlib import import_module

        log = import_module("office_middleware_test.room_power_history")
        scope = dict(actor="test-user", thread="test-thread")
        log.begin(scope, "first", "turn on")
        log.begin(scope, "second", "turn off")
        log.finish(scope, "second", ("power", "binding", True, False))
        log.finish(scope, "first", ("power", "binding", False, True))
        for message, text in (("first", "turn on"), ("second", "turn off")):
            self.assertEqual(log.begin(scope, message, text), "boundary")
        self.assertEqual(log.observed(scope, "next", ("first", "second"), {"binding": "lamp"}), ({}, None))

    def test_room_history_recovers_an_old_ack_only_from_the_bound_field_ledger(self):
        import sqlite3
        from contextlib import closing
        from importlib import import_module

        log = import_module("office_middleware_test.room_power_history")
        root = self.binding.parent / "LocalDecisionModels" / "OfficeGateway"
        root.mkdir(parents=True)
        scope = dict(actor="test-user", thread="test-thread", port=18770, web_score_key_file=str(root / "test.key"))
        target = dict(gateway_identity="test-gateway", room_id=1, node_id=3, product_type=3)
        ledger = root / "turns.sqlite"
        site = dict(scope, environment="office", grant_mode="repeatable", ledger=str(ledger), grant="test",
                    target=target)
        (root / "turn.json").write_text(json.dumps(site), encoding="utf-8")
        (root / "status.json").write_text(json.dumps(target), encoding="utf-8")
        with closing(sqlite3.connect(ledger)) as db, db:
            db.executescript("""
                CREATE TABLE grant_messages(enrollment, message, kind, cycle, refusal);
                CREATE TABLE repeatable_grants(id, binding);
                CREATE TABLE trials(grant_id, message, receipt);
                CREATE TABLE prepared(grant_id, trial_id);
                CREATE TABLE restorations(grant_id);
                CREATE TABLE verified_recoveries(cycle);
                CREATE TABLE absolute_closures(trial);
                INSERT INTO grant_messages VALUES('test','old','open','cycle',NULL);
                INSERT INTO prepared VALUES('cycle','field-trial');
            """)
            db.execute("INSERT INTO repeatable_grants VALUES('test',?)",
                       (json.dumps(["office", scope["actor"], scope["thread"], target]),))
            receipt = dict(status="applied", restore_ref="old", executed=True, gateway_ack=True,
                           power_before=False, power_after=True)
            db.execute("INSERT INTO trials VALUES('cycle','old',?)", (json.dumps(receipt),))
        labels = {"primary:test": "lamp"}
        log.begin(scope, "turn", "undo")
        self.assertEqual(log.observed(scope, "turn", ("old",), labels)[1], "lamp")
        self.assertEqual(log.observed(scope, "turn", ("old", "unknown-turn"), labels), ({}, None))
        with closing(sqlite3.connect(ledger)) as db, db:
            db.execute("INSERT INTO absolute_closures VALUES('field-trial')")
        self.assertEqual(log.observed(scope, "turn", ("old",), labels), ({}, None))

    def test_primary_restore_wording_reaches_the_room_model_even_without_a_receipt(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_lamp_control=True,
                      web_score_key_file=str(self.binding.with_suffix(".key")))
        self.binding.write_text(json.dumps(policy))
        row = dict(label="灯2", display_name="筒灯", product_type=3, demo_lamp=True,
                   online=True, state={"power": True})
        snapshot = dict(devices=[row], observed_at=datetime.now(UTC).isoformat())
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        model.invoke.return_value = AIMessage(content=json.dumps(dict(
            mode="advice", model="home-decision-9b", executed=False, inference_ms=15,
            observed_at=snapshot["observed_at"], action="clarify", target=None)))
        dispatch = Mock(side_effect=AssertionError("unexpected field command"))
        with patch.dict(self.route.__globals__, read_status=Mock(return_value=snapshot), request_lamp=dispatch):
            for i, raw in enumerate(("恢复办公室演示灯", "请把演示灯恢复到刚才操作之前。")):
                with self.subTest(raw=raw):
                    human = HumanMessage(content=raw, id=f"restore-{i}")
                    request = SimpleNamespace(model=model, state={"messages": [human]})
                    self.route(request)
                    self.assertEqual(model.invoke.call_count, i + 1)
                    system, user = model.invoke.call_args.args[0]
                    schema, payload = system.content.split("\n", 1)
                    self.assertEqual(schema, "residential.room.observation.v4")
                    observation = json.loads(payload)
                    self.assertEqual(observation["devices"], [row])
                    self.assertEqual(observation["completed_power_changes"], [])
                    self.assertIsNone(observation["latest_change"])
                    self.assertEqual(user.content, raw)
        dispatch.assert_not_called()

    def test_model_selected_responses_do_not_dispatch_embedded_commands(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_lamp_control=True,
                      web_score_key_file=str(self.binding.with_suffix(".key")))
        self.binding.write_text(json.dumps(policy))
        snapshot = dict(devices=[dict(label="灯1", product_type=3, demo_lamp=True, online=True,
                                      state={"power": False})], observed_at=datetime.now(UTC).isoformat())
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        raw = "  把「恢复演示灯」写进使用说明。  "
        cases = (("help_request", {"topic": "recovery"}, "没有可供恢复的开关记录"),
                 ("text_request", {}, "处理文字"), ("hold", {}, "保持"),
                 ("future_rule", {}, "自动操作"))
        with patch.dict(self.route.__globals__, read_status=Mock(return_value=snapshot)), patch(
            "http.client.HTTPConnection", side_effect=AssertionError("unexpected hardware call")
        ):
            for i, (action, extra, expected) in enumerate(cases):
                model.invoke.return_value = AIMessage(content=json.dumps(dict(
                    mode="advice", model="home-decision-9b", executed=False, inference_ms=7,
                    observed_at=snapshot["observed_at"], action=action, target=None, **extra)))
                human = HumanMessage(content=raw, id=f"purpose-{i}")
                reply = self.route(SimpleNamespace(model=model, state={"messages": [human]})).result[0]
                self.assertIn(expected, reply.content)
                self.assertEqual(model.invoke.call_count, i + 1)
                self.assertEqual(model.invoke.call_args.args[0][1].content, raw)

    def test_room_turn_off_uses_raw_score_without_open_history(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage
        from office_middleware_test.lamp_score_receipt import verify_named, lamp_context

        ns = self.route.__globals__
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic-office-score-key" * 2)
        identity = "a" * 64
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_named_lamp_control=True,
                      web_score_key_file=str(key), service_key="fixture", host="127.0.0.1", port=18770)
        self.binding.write_text(json.dumps(policy))
        name = "合成灯"
        parts = [{"type": "text", "text": "  请关闭办公室的合成灯！"},
                 {"type": "text", "text": " 其他灯保持原状。  "}]
        words = "  请关闭办公室的合成灯！\n 其他灯保持原状。  "
        sampled = datetime.now(UTC).isoformat()
        row = dict(label="灯1", display_name=name, product_type=3, state={"power":True}, online=True)
        snap = dict(devices=[row], observed_at=sampled, absolute_lamp_power=True,
                    lamp_bindings={name:dict(bound=True,target_handle=identity)})
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        model.invoke.return_value = AIMessage(content=json.dumps(dict(mode="advice",model="home-decision-9b",
            executed=False, target="灯1",action="turn_off", observed_at=sampled, inference_ms=17)))
        request = SimpleNamespace(model=model,state={"messages":[HumanMessage(content=parts,id="fresh")]})
        receipt = dict(environment="fixture",lamp_name=name,target_handle=identity,message="fresh",
                       model_action="turn_off",requested_power=False,power_after=False,gateway_ack=True,
                       executed=True,status="power_observed")
        with patch.dict(ns, read_status=Mock(return_value=snap)), patch.object(ns["http"].client, "HTTPConnection") as http:
            conn = http.return_value
            resp = conn.getresponse.return_value
            resp.status=200
            resp.read.return_value=json.dumps(receipt).encode()
            reply=self.route(request).result[0]
            self.assertTrue(reply.content.startswith("操作前网关读数为开。DGX 建议 turn_off，推理 17 毫秒。"))
            self.assertIn("已读回关闭",reply.content)
            frame, original = model.invoke.call_args.args[0]
            self.assertEqual(original.content,words)
            self.assertNotIn("absolute_lamp_power",frame.content)
            self.assertEqual(model.invoke.call_count,1)
            method,path,data,_=conn.request.call_args.args
            self.assertEqual((method,path),("POST","/absolute-lamp-turn"))
            body=json.loads(data)
            self.assertEqual(body["text"],words)
            self.assertNotIn("restore_for",body)
            verify_named(key,body["advice"],lamp_context("test-user","test-thread","fresh",words,identity),name)
            request.state["messages"] = [HumanMessage(content=words, id="second")]
            resp.read.return_value=json.dumps({**receipt,"message":"second","gateway_ack":False}).encode()
            self.assertNotIn("已读回关闭",self.route(request).result[0].content)
            request.state["messages"] = [HumanMessage(content=words, id="pending")]
            pending = {**receipt, "message":"pending", "status":"pending_reconciliation", "executed":None}
            del pending["gateway_ack"], pending["power_after"]
            resp.read.return_value=json.dumps(pending).encode()
            text = self.route(request).result[0].content
            self.assertIn("操作前网关读数为开", text)
            self.assertIn("尚未确认操作后的灯态", text)
            self.assertNotIn("已读回关闭", text)

    def test_named_open_reuses_fresh_room_score_and_records_field_restore_reference(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage
        from office_middleware_test.lamp_score_receipt import lamp_context, verify_named

        ns = self.route.__globals__
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic-office-score-key" * 2)
        handle = "a" * 64
        name = "合成灯"
        raw = "  请打开办公室的合成灯！  "
        sampled = datetime.now(UTC).isoformat()
        self.binding.write_text(json.dumps(dict(actor="test-user", thread="test-thread", room_advice=True,
            room_named_lamp_control=True, web_score_key_file=str(key), host="127.0.0.1", port=18770, service_key="test")))
        row = dict(label="灯1", display_name=name, product_type=3, online=True, state={"power": False})
        snapshot = dict(devices=[row], observed_at=sampled, lamp_bindings={name:dict(bound=True,target_handle=handle)})
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        model.invoke.return_value = AIMessage(content=json.dumps(dict(mode="advice", model="home-decision-9b",
            executed=False, target="灯1", action="turn_on", inference_ms=23, observed_at=sampled)))
        request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=raw, id="opened")]})
        receipt = dict(environment="fixture", lamp_name=name, target_handle=handle, message="opened",
                       restore_ref="opened", model_action="turn_on", power_after=True, gateway_ack=True,
                       executed=True, status="applied")
        with patch.dict(ns, read_status=Mock(return_value=snapshot)), patch.object(ns["http"].client, "HTTPConnection") as http:
            connection = http.return_value
            response = connection.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(receipt).encode()
            reply = self.route(request).result[0]
        self.assertEqual(model.invoke.call_count, 1)
        self.assertEqual(model.invoke.call_args.args[0][1].content, raw)
        method, path, data, _ = connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/named-lamp-turn"))
        body = json.loads(data)
        context = lamp_context("test-user", "test-thread", "opened", body["text"], handle)
        signed = verify_named(key, body["advice"], context, name)
        self.assertEqual((signed["power_before"], signed["model_action"], signed["inference_ms"]), (False, "turn_on", 23))
        self.assertEqual(reply.additional_kwargs["office_lamp_restore_ref"], "opened")
        self.assertEqual(reply.additional_kwargs["office_lamp_target"], handle)

    def test_group_absolute_off_scores_original_for_each_child_and_needs_no_open_receipts(self):
        self.check_group_power(False, "两条灯带都熄了吧", ("灯带1", "灯带2"), "全部灯带")

    def test_group_absolute_on_accepts_registered_names_with_punctuation(self):
        self.check_group_power(True, "  把这里的灯全点亮吧。  ", ("茶水区（A）", "展厅·北"), "全部灯具")

    def test_reviewed_room_power_changes_only_the_members_that_need_it(self):
        names = ("茶水区（A）", "展厅·北")
        for goal, text in ((True, "  可以把这些灯都点亮了。  "), (False, "请把灯都熄了。")):
            with self.subTest(goal=goal):
                self.check_group_power(goal, text, names, "全部灯具", room_score=True)

    def test_group_packet_sends_raw_text_and_verifies_every_member(self):
        self.check_group_power(True, "  把这些灯都点亮吧。  ", ("灯一", "灯二", "灯三", "灯四"),
                               "全部灯具", room_score=True, packet=True)

    def test_missing_group_packet_receipt_never_falls_back_to_individual_writes(self):
        self.check_group_power(True, "灯都开一下", ("灯一", "灯二", "灯三"), "全部灯具",
                               room_score=True, packet=True, lose_reply=True)

    def test_group_field_pending_with_at_goal_readback_does_not_confirm_any_write(self):
        self.check_group_power(True, "灯都开一下", ("灯一", "灯二", "灯三"), "全部灯具",
                               room_score=True, packet=True, field_pending=True)

    def test_pending_group_cannot_reconcile_against_the_original_observation(self):
        self.check_group_power(True, "灯都开一下", ("灯一", "灯二", "灯三"), "全部灯具",
                               room_score=True, packet=True, field_pending=True, cached_read=True)

    def test_prior_power_mismatch_names_the_blocking_lamp_without_sending_again(self):
        self.check_group_power(True, "把灯都打开", ("灯一", "灯二", "灯三"), "全部灯具",
                               room_score=True, packet=True, prior_blocked=True)

    def check_group_power(self, goal, text, names, group, *, room_score=False, packet=False, lose_reply=False,
                          field_pending=False, cached_read=False, prior_blocked=False):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage
        from office_middleware_test.lamp_score_receipt import verify_named, lamp_context

        ns = self.route.__globals__
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic-office-score-key" * 2)
        policy = dict(actor="test-user", thread="test-thread", room_batch_control=True, room_named_lamp_control=True,
                      web_score_key_file=str(key), service_key="fixture", host="127.0.0.1", port=18770)
        rows = [dict(label=name, display_name=name, product_type=3, state={"power": i==0}, online=True)
                for i,name in enumerate(names)]
        handles = {name:str(i)*64 for i,name in enumerate(names)}
        bindings = {name:{"target_handle":handle,"bound":True} for name,handle in handles.items()}
        snap = dict(devices=rows, observed_at=datetime.now(UTC).isoformat(), absolute_lamp_power=True, lamp_bindings=bindings)
        if packet:
            snap["group_lamp_power"] = True
        action = "turn_on" if goal else "turn_off"
        plan = dict(text=text, group=group, action=action, members=[dict(label=n,name=n) for n in names],
                    lamp_handles=handles)
        if room_score:
            plan["decision_source"] = "room"
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        def score(inputs, **kwargs):
            frame, user = inputs
            self.assertEqual(user.content, text)
            obs = json.loads(frame.content.split(chr(10),1)[1])
            if room_score:
                self.assertEqual([row["display_name"] for row in obs["devices"]], list(names))
                return AIMessage(content=json.dumps(dict(model="home-decision-9b", mode="advice", executed=False,
                    target="group", group=group, members=list(names), action=action,
                    observed_at=obs["observed_at"], inference_ms=3)))
            return AIMessage(content=json.dumps(dict(model="home-decision-9b",mode="advice",executed=False,
                lamp_name=obs["lamp_name"], power_before=obs["power"],inference_ms=3,
                model_action=action if obs["power"] != goal else "keep")))
        model.invoke.side_effect = score
        seen = []
        def connection(*args, **kwargs):
            conn=Mock()
            def post(method, path, data, headers):
                if packet:
                    from office_middleware_test.lamp_score_receipt import verify_lamp_group, request_digest
                    self.assertEqual((method, path), ("POST", "/absolute-lamp-group"))
                    body = json.loads(data)
                    self.assertEqual(body["text"], text)
                    context = request_digest(policy["actor"], policy["thread"], body["message"], text)
                    signed = verify_lamp_group(key, body["advice"], context)
                    self.assertEqual([m["name"] for m in signed["members"]], list(names))
                    if prior_blocked:
                        conn.getresponse.return_value.status = 200
                        conn.getresponse.return_value.read.return_value = json.dumps({
                            "message": body["message"], "status": "previous_power_unresolved", "executed": False,
                            "blocked_member": signed["members"][-1]["message"]}).encode()
                        return
                    items = []
                    for m in signed["members"]:
                        name = m["name"]
                        self.assertEqual(m["handle"], handles[name])
                        write = m["before"] != goal
                        if write:
                            seen.append((name, m["message"]))
                        items.append(dict(message=m["message"], lamp_name=name, environment="fixture",
                                          target_handle=m["handle"], requested_power=goal, power_after=goal,
                                          model_action=action if write else "keep", gateway_ack=write,
                                          status="power_observed" if write else "already_at_state", executed=write))
                    conn.getresponse.return_value.status = 200
                    conn.getresponse.return_value.read.return_value = json.dumps({
                        "message": body["message"], "status": "verified", "packet_acknowledged": True,
                        "members": items}).encode()
                    if lose_reply:
                        conn.getresponse.side_effect = ConnectionResetError()
                    if field_pending:
                        conn.getresponse.return_value.read.return_value = json.dumps({
                            "message": body["message"], "status": "pending_reconciliation", "executed": None}).encode()
                    return
                self.assertEqual((method, path),("POST","/absolute-lamp-turn"))
                body=json.loads(data)
                self.assertEqual(body["text"],text)
                self.assertNotIn("restore_for",body)
                name=body["advice"]["lamp_name"]
                handle=handles[name]
                self.assertEqual(body["target_handle"],handle)
                verify_named(key,body["advice"],lamp_context(policy["actor"],policy["thread"],body["message"],text,handle),name)
                seen.append((name,body["message"]))
                write=body["advice"]["power_before"] != goal
                response=dict(message=body["message"],lamp_name=name,environment="fixture",target_handle=handle,
                    model_action=body["advice"]["model_action"],requested_power=goal,power_after=goal,
                    status="power_observed" if write else "already_at_state",executed=write)
                if write: response["gateway_ack"]=True
                conn.getresponse.return_value.status=200
                conn.getresponse.return_value.read.return_value=json.dumps(response).encode()
            conn.request.side_effect=post
            return conn
        def read(_policy, **options):
            live = [{**r, "state": {"power": goal if any(n == r["display_name"] for n, _ in seen)
                                    else r["state"]["power"]}} for r in rows]
            stamp = snap["observed_at"] if cached_read else datetime.now(UTC).isoformat()
            return dict(snap, devices=live, observed_at=stamp)
        with patch.dict(ns,read_status=read), patch.object(ns["http"].client,"HTTPConnection",connection):
            request = SimpleNamespace(model=model)
            message = "group-child-" + action
            reply=ns["execute_room_batch"](request, policy, message, [], reviewed_plan=plan)
            repeated=ns["execute_room_batch"](request, policy, message, [], reviewed_plan=plan)
        self.assertIn("已处理", repeated.result[0].content)
        if prior_blocked:
            report = reply.result[0].response_metadata["office_batch_readback"]
            self.assertEqual(report["field_group_status"], "previous_power_unresolved")
            self.assertEqual(report["verified_writes"], 0)
            self.assertIn("灯三 · 上次操作的网关确认与读回不一致", reply.result[0].content)
            self.assertNotIn("整批执行结果待核对", reply.result[0].content)
            self.assertEqual(repeated.result[0].response_metadata["office_batch_readback"], report)
            self.assertEqual(seen, [])
            return
        if lose_reply or field_pending:
            self.assertIn("执行结果待核对", reply.result[0].content)
            self.assertEqual(len(seen), sum(r["state"]["power"] is not goal for r in rows))
            timing = reply.result[0].response_metadata["office_batch_timing"]
            self.assertEqual(timing["verified_writes"], 0)
            self.assertEqual(timing.get("field_group_status"), "pending_reconciliation" if field_pending else None)
            report = reply.result[0].response_metadata["office_batch_readback"]
            self.assertFalse(report["write_receipts_complete"])
            self.assertEqual(report["at_goal"], None if cached_read else len(names))
            self.assertEqual(report["status"], "unavailable" if cached_read else "pending_reconciliation")
            self.assertEqual(repeated.result[0].response_metadata["office_batch_readback"], report)
            return
        self.assertEqual(reply.result[0].response_metadata["office_batch_readback"]["at_goal"], len(names))
        self.assertIn("网关已确认并读回", reply.result[0].content)
        self.assertIn("已是目标状态", reply.result[0].content)
        expected = [row["display_name"] for row in rows if not room_score or row["state"]["power"] != goal]
        self.assertEqual([name for name,_ in seen], expected)
        self.assertEqual(len(set(child for _,child in seen)), len(expected))
        self.assertEqual(model.invoke.call_count, 1 if room_score else len(names))

    def test_native_employee_group_needs_no_confirmation_when_every_member_is_already_at_goal(self):
        from copy import deepcopy
        from datetime import UTC, datetime, timedelta
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, MessagesState, StateGraph

        ns = self.route.__globals__
        label = "双路继电器1"
        names = ["壁灯一", "壁灯二", "壁灯三", "壁灯四"]
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_batch_control=True,
                      room_named_lamp_control=True, channel_control=True, web_score_key_file="test-key",
                      room_batch_contacts=[[label, 1], [label, 2]])
        self.binding.write_text(json.dumps(policy))
        for case in ("all_off", "all_on", "all_contacts", "mixed", "drift", "denied", "rebound", "stale", "offline"):
            with self.subTest(case=case):
                contacts = case == "all_contacts"
                goal = case in ("all_on", "all_contacts")
                raw = "  全都收灯吧。  " if not goal else ("请合上两路触点" if contacts else "都点亮")
                action = "close_contact" if contacts else ("turn_on" if goal else "turn_off")
                stamp = datetime.now(UTC) - timedelta(seconds=1)
                rows = [dict(label=n, display_name=n, online=True, product_type=3, state={"power": goal}) for n in names]
                rows.append(dict(label=label, product_type=7, online=True, state={"channel_power": {"1": True, "2": True}}))
                if case == "mixed":
                    rows[0]["state"]["power"] = not goal
                if case == "offline":
                    rows[0]["online"] = False
                start = dict(observed_at=stamp.isoformat(), devices=rows,
                             lamp_bindings={n: dict(bound=True, target_handle=str(i)*64) for i, n in enumerate(names)})
                final = deepcopy(start)
                final["observed_at"] = (stamp - timedelta(minutes=2) if case == "stale" else datetime.now(UTC)).isoformat()
                if case == "drift":
                    final["devices"][-2]["state"]["power"] = True
                if case == "rebound":
                    final["lamp_bindings"][names[0]]["target_handle"] = "d"*64
                read = Mock(side_effect=[start, "拒绝查询" if case == "denied" else final])
                model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
                def vote(messages, **options):
                    system, user = messages
                    self.assertIsInstance(system, SystemMessage)
                    self.assertEqual(user.content, raw)
                    frame = json.loads(system.content.split("\n", 1)[1])
                    self.assertEqual(frame["devices"], rows)
                    return AIMessage(content=json.dumps(dict(mode="advice", executed=False, model="home-decision-9b",
                        observed_at=frame["observed_at"], inference_ms=1, target="group", action=action,
                        group="全部双路继电器" if contacts else "全部灯具", members=[label] if contacts else names)))
                model.invoke.side_effect = vote
                graph = StateGraph(MessagesState)
                def handler(state):
                    return {"messages": self.route(SimpleNamespace(model=model, state=state)).result}
                graph.add_node("room", handler)
                graph.add_edge(START, "room")
                graph.add_edge("room", END)
                app = graph.compile(checkpointer=InMemorySaver())
                write = Mock(side_effect=AssertionError("Unexpected device control"))
                with patch.dict(ns, read_status=read, request_lamp=write, request_channel_change=write):
                    answer = app.invoke({"messages": [HumanMessage(content=raw, id=case)]},
                                        {"configurable": {"thread_id": case}})
                model.invoke.assert_called_once()
                write.assert_not_called()
                self.assertEqual(read.call_count, 1 if case in ("mixed", "offline") else 2)
                if case in ("mixed", "drift"):
                    self.assertTrue(answer.get("__interrupt__"))
                    from office_middleware_test import lamp_review
                    saved = json.loads(lamp_review.lookup(policy, case)["offer"])
                    self.assertEqual(saved["batch"]["room_model_format"], "v4")
                elif case.startswith("all_"):
                    self.assertFalse(answer.get("__interrupt__"))
                    reply = answer["messages"][-1]
                    report = reply.response_metadata["office_batch_readback"]
                    self.assertEqual(report["verified_writes"], 0)
                    self.assertEqual(report["observed_at"], final["observed_at"])
                    self.assertEqual(report["at_goal"], 2 if contacts else 4)
                    self.assertIn("无需写入", reply.content)
                else:
                    self.assertFalse(answer.get("__interrupt__"))
                    self.assertNotIn("无需写入", answer["messages"][-1].content)

    def test_final_group_snapshot_catches_drift_and_duplicate_delivery_never_resends(self):
        from contextlib import closing
        from copy import deepcopy
        from datetime import UTC, datetime, timedelta
        from unittest.mock import Mock
        from office_middleware_test import room_batch as batch

        ns = self.route.__globals__
        names = ["灯带1", "灯带2"]
        labels = ["灯1", "灯2"]
        handles = {n: str(i) * 64 for i, n in enumerate(names)}
        plan = dict(text="两条灯带都熄了吧", action="turn_off", group="全部灯带", decision_source="room",
                    members=[dict(label=l, name=n) for l, n in zip(labels, names)], lamp_handles=handles)
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic-office-group-key" * 2)
        policy = dict(actor="employee", thread="room", room_named_lamp_control=True, web_score_key_file=str(key))
        stamp = datetime.now(UTC) - timedelta(seconds=1)
        start = dict(observed_at=stamp.isoformat(), absolute_lamp_power=True,
                     devices=[dict(label=l, display_name=n, product_type=3, online=True, state={"power": i == 1})
                              for i, (l, n) in enumerate(zip(labels, names))],
                     lamp_bindings={n: dict(bound=True, target_handle=h) for n, h in handles.items()})
        decision = dict(model="home-decision-9b", action="turn_off", target="group", group="全部灯带",
                        executed=False, mode="advice", members=labels, observed_at=start["observed_at"], inference_ms=2)

        start["devices"].append(dict(label="灯3", display_name="台灯", product_type=3, online=True,
                                     state={"power": True}))
        start["lamp_bindings"]["台灯"] = dict(bound=True, target_handle="f" * 64)
        for case, expected in (("drift", "mismatch"), ("clean", "verified"), ("rebound", "unavailable"),
                               ("retained_changed", "mismatch"), ("retained_offline", "unavailable"),
                               ("retained_missing", "unavailable"), ("retained_rebound", "unavailable"),
                               ("denied", "unavailable"), ("repeated_sample", "unavailable")):
            with self.subTest(case=case), closing(batch.database()) as db:
                final = deepcopy(start)
                final["devices"][0]["state"]["power"] = case == "drift"
                final["devices"][1]["state"]["power"] = False
                if case != "repeated_sample":
                    final["observed_at"] = datetime.now(UTC).isoformat()
                if case == "rebound":
                    final["lamp_bindings"][names[0]]["target_handle"] = "c" * 64
                if case == "retained_changed":
                    final["devices"][-1]["state"]["power"] = False
                if case == "retained_offline":
                    final["devices"][-1]["online"] = False
                if case == "retained_missing":
                    final["devices"].pop()
                if case == "retained_rebound":
                    final["lamp_bindings"]["台灯"]["target_handle"] = "c" * 64
                read = Mock(side_effect=[start, "读取被拒绝" if case == "denied" else final])
                def write(_request, _policy, child, history, cmd, **kw):
                    self.assertEqual(kw["room_named"]["name"], names[1])
                    return ns["chat_reply"](json.dumps(dict(message=child, status="power_observed",
                                                            executed=True, gateway_ack=True, power_after=False)))
                send = Mock(side_effect=write)
                with patch.dict(ns, read_status=read, registered_model=lambda *_: True,
                                score_room=Mock(return_value=decision), request_lamp=send):
                    args = (object(), policy, case, [])
                    first = ns["execute_room_batch"](*args, reviewed_plan=plan).result[0]
                    again = ns["execute_room_batch"](*args, reviewed_plan=plan).result[0]
                state, = db.execute("SELECT state FROM batches WHERE source=?", (case,)).fetchone()
                self.assertEqual(state, "complete" if case == "clean" else "requires_review")
                report = first.response_metadata["office_batch_readback"]
                self.assertEqual((report["status"], report["verified_writes"]), (expected, 1))
                self.assertEqual(report["at_goal"], {"clean": 2, "drift": 1, "retained_changed": 2}.get(case))
                if expected != "unavailable":
                    self.assertEqual(report["retained_lamps"], 1)
                    self.assertEqual(report["retained_lamps_changed"], int(case == "retained_changed"))
                    self.assertIn("清单外", first.content)
                    self.assertIn("清单外", again.content)
                self.assertEqual(again.response_metadata["office_batch_readback"], report)
                self.assertEqual(read.call_count, 2)
                send.assert_called_once()

    def test_group_readback_requests_the_older_named_lamps_endpoint(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock

        ns = self.route.__globals__
        policy = dict(actor="staff", thread="thread", status=dict(host="127.0.0.1", port=18774, service_key="test"))
        stamp = datetime.now(UTC).isoformat()
        row = dict(name="Lamp A", online=True, power=False, bound=True, target_handle="a" * 64)
        conn = Mock()
        reply = conn.getresponse.return_value
        reply.status = 200

        def respond(limit):
            nonce = json.loads(conn.request.call_args.args[2])["request_id"]
            return json.dumps(dict(request_id=nonce, observed_at=stamp, lamps=[row])).encode()

        reply.read.side_effect = respond
        with patch.object(ns["http"].client, "HTTPConnection", return_value=conn):
            sample = ns["read_status"](policy, named_inventory=True)
        self.assertEqual(conn.request.call_args.args[:2], ("POST", "/named-lamps"))
        self.assertEqual(sample["observed_at"], stamp)
        self.assertIs(sample["devices"][0]["state"]["power"], False)
        self.assertEqual(sample["lamp_bindings"]["Lamp A"]["target_handle"], row["target_handle"])

    def test_group_reads_one_fresh_catalog_only_when_members_are_missing_bindings(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock, call

        ns = self.route.__globals__
        targets = [dict(label=str(i), name=f"灯{i}") for i in range(4)]
        rows = {t["label"]: dict(display_name=t["name"], online=True, state={"power": False}) for t in targets}
        bindings = {t["name"]: dict(bound=True, target_handle=t["label"] * 64) for t in targets}
        now = datetime.now(UTC).isoformat()
        catalog = dict(devices=list(rows.values()), lamp_bindings=bindings, observed_at=now)
        for known in (0, 2, 4):
            with self.subTest(known=known):
                read = Mock(return_value=catalog)
                sample = dict(lamp_bindings=dict(list(bindings.items())[:known]), observed_at=now)
                with patch.dict(ns, read_status=read):
                    for _ in range(2):
                        found = ns["group_lamp_observations"]({}, sample, rows, targets)
                        self.assertEqual({n: v["target_handle"] for n, v in found.items()},
                                         {n: b["target_handle"] for n, b in bindings.items()})
                self.assertEqual(read.call_args_list, [call({}, named_inventory=True)] * (2 if known < 4 else 0))

    def test_old_room_reader_checks_group_bindings_against_one_live_named_inventory(self):
        from datetime import UTC, datetime, timedelta
        from unittest.mock import Mock, call

        ns = self.route.__globals__
        policy = {"room_named_lamp_control": True}
        names = ["灯带1", "灯带2"]
        plan = dict(action="turn_off", group="全部灯带", members=[dict(label=n, name=n) for n in names],
                    lamp_handles={n: str(i) * 64 for i, n in enumerate(names)})
        stamp = datetime.now(UTC)
        initial = {"observed_at": (stamp - timedelta(seconds=1)).isoformat()}
        rows = [dict(label=n, display_name=n, online=True, product_type=3, state={"power": False}) for n in names]
        final = dict(observed_at=stamp.isoformat(), devices=rows)
        for case in ("verified", "different_power", "expired", "different_binding", "retained_without_baseline"):
            with self.subTest(case=case):
                observed = stamp - timedelta(seconds=60) if case == "expired" else stamp
                bindings = {n: dict(bound=True, target_handle=h) for n, h in plan["lamp_handles"].items()}
                if case == "different_binding":
                    bindings[names[0]]["target_handle"] = "c" * 64
                catalog = dict(devices=[dict(rows[0], state={"power": case == "different_power"}), rows[1]],
                               lamp_bindings=bindings, observed_at=observed.isoformat())
                observed_final = final
                if case == "retained_without_baseline":
                    other = dict(label="台灯", display_name="台灯", online=True, product_type=3, state={"power": True})
                    observed_final = {**final, "devices": [*rows, other]}
                read = Mock(side_effect=[observed_final, catalog])
                with patch.dict(ns, read_status=read):
                    report = ns["batch_readback"](policy, plan, initial, {}, 1)
                self.assertEqual(report["status"], "verified" if case == "verified" else "unavailable")
                self.assertEqual(read.call_args_list, [call(policy, room=True), call(policy, named_inventory=True)])

    def test_registered_thread_without_its_employee_cannot_fall_through_to_mock_preview(self):
        import asyncio
        from unittest.mock import AsyncMock, Mock

        self.binding.write_text(json.dumps({"actor": "employee", "thread": "registered"}))
        plugin = self.route.__globals__
        middleware = plugin["LampTurn"]()
        for actor in (None, "someone-else"):
            cfg = {"thread_id": "registered"}
            if actor is not None:
                cfg["user"] = actor
            fallback = Mock(return_value="mock-preview")
            async_fallback = AsyncMock(return_value="mock-preview")
            read = Mock(side_effect=AssertionError("unexpected gateway read"))
            with self.subTest(actor=actor), patch.dict(plugin, {
                "runtime_config": lambda _: {"configurable": cfg}, "read_status": read,
            }):
                sync = middleware.wrap_model_call(object(), fallback)
                async_result = asyncio.run(middleware.awrap_model_call(object(), async_fallback))
                for reply in (sync, async_result):
                    self.assertIn("无法核实此对话的员工身份", reply.result[0].content)
                fallback.assert_not_called()
                async_fallback.assert_not_awaited()
                read.assert_not_called()

        with patch.dict(plugin, {"runtime_config": lambda _: {
            "configurable": {"thread_id": "another-thread", "user": "employee"}
        }}):
            self.assertEqual(middleware.wrap_model_call(object(), lambda _: "other-agent"), "other-agent")

    def test_stream_emits_only_the_field_receipt_after_two_model_decisions(self):
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        from langchain_core.messages import HumanMessage
        from langgraph.graph import END, START, MessagesState, StateGraph

        score = self.route.__globals__["score_advice"]
        model = FakeListChatModel(responses=['{"executed": false}'] * 2)
        final = "网关确认开灯，已读回开启。"

        def decide(state):
            request = SimpleNamespace(model=model)
            for frame in ("room", "lamp"):
                result = score(request, frame, state["messages"][-1].content)
                self.assertEqual(json.loads(result.content), {"executed": False})
            return {"messages": self.route.__globals__["chat_reply"](final).result}

        graph = StateGraph(MessagesState)
        graph.add_node("decide", decide)
        graph.add_edge(START, "decide")
        graph.add_edge("decide", END)
        messages = graph.compile().stream({"messages": [HumanMessage(content="开灯")]}, stream_mode="messages")
        self.assertEqual("".join(msg.content for msg, _ in messages), final)

    def test_room_advice_routes_unmatched_language_before_lamp_command_matching(self):
        from langchain_core.messages import AIMessage, HumanMessage
        from unittest.mock import Mock

        self.binding.write_text(json.dumps({"actor":"test-user","thread":"test-thread","room_advice":True}))
        text = "我觉得有点暗"
        request = SimpleNamespace(model=Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1"),
                                  state={"messages":[HumanMessage(content=text,id="test")]})
        snap = {"observed_at":"2026-01-01T00:00:00+00:00","devices":[{"label":"合成灯","product_type":3,"online":True,"state":{"power":False}}]}
        request.model.invoke.return_value = AIMessage(content=json.dumps({
            "mode":"advice","model":"home-decision-9b","observed_at":snap["observed_at"],
            "target":"clarify","action":"clarify","inference_ms":10,"executed":False}))
        with patch.dict(self.route.__globals__, {"read_status":Mock(return_value=snap)}):
            reply = self.route(request)
        self.assertIn("请说明",reply.result[0].content)
        frame, user = request.model.invoke.call_args.args[0]
        self.assertEqual(user.content,text)
        self.assertEqual(json.loads(frame.content.split("\n", 1)[1]), dict(snap, completed_power_changes=[], latest_change=None))

    def test_invalid_employee_blocks_do_not_trigger_a_partial_command(self):
        from langchain_core.messages import HumanMessage
        from unittest.mock import Mock

        self.binding.write_text(json.dumps(dict(actor="test-user", thread="test-thread", room_advice=True)))
        model, read = Mock(), Mock()
        first = {"type": "text", "text": "打开办公室演示灯"}
        with patch.dict(self.route.__globals__, read_status=read):
            for content in ([], [{"type": "text", "text": " "}], [first, {"type": "image_url", "image_url": {}}],
                            [first, {"type": "text"}], [first, {"type": "text", "text": "灯" * 512}]):
                with self.subTest(content=content):
                    request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=content, id="m")]})
                    self.assertIn("请用简短文字", self.route(request).result[0].content)
        model.invoke.assert_not_called()
        read.assert_not_called()

    def test_unconnected_socket_reports_nothing_sent(self):
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            self.assertIn("本条指令未发送到办公室", self.turn(reserved.getsockname()[1]))

    def test_legacy_room_questions_use_the_registered_scorer_and_authorized_inventory(self):
        from langchain_core.messages import AIMessage, HumanMessage
        from unittest.mock import Mock

        policy = {"actor": "test-user", "thread": "test-thread", "status": {"port": 18774},
                  "property_control": True, "room_batch_control": True}
        self.binding.write_text(json.dumps(policy))
        snapshot = {"devices": [{"label": "测试灯", "product_type": 3, "online": True, "state": {"power": False}}],
                    "observed_at": "2026-12-07T00:00:00Z"}
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        def ask(text):
            return self.route(SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text,id="q")]})).result[0].content
        answer = dict(mode="advice", model="home-decision-9b", executed=False, observed_at=snapshot["observed_at"],
                      target="room", action="list_devices", inference_ms=1)
        model.invoke.return_value = AIMessage(content=json.dumps(answer))
        read = Mock(return_value=snapshot)
        with patch.dict(self.route.__globals__, {"read_status": read}):
            for question in ("办公室都有哪些设备？", "这里一共登记了几样东西", "这里有哪些灯和窗帘？"):
                self.assertIn("1 台已登记设备", ask(question))
                system, user = model.invoke.call_args.args[0]
                self.assertEqual(user.content, question)
                self.assertEqual(json.loads(system.content.split("\n", 1)[1]), dict(snapshot, completed_power_changes=[], latest_change=None))
            model.invoke.return_value = AIMessage(content=json.dumps({**answer, "target": "group", "action": "turn_on"}))
            self.assertIn("未启用批量控制", ask("把所有的灯都点亮"))
            read.return_value = "现场拒绝整房读取"
            count = model.invoke.call_count
            self.assertEqual(ask("办公室都有哪些设备？"), "现场拒绝整房读取")
            self.assertEqual(model.invoke.call_count, count + 1)
            self.assertEqual(model.invoke.call_args.args[0][0].content, "residential.request.purpose.v1\n{}")
            self.binding.write_text(json.dumps({**policy, "room_advice": False}))
            model.invoke.return_value = AIMessage(content=json.dumps(purpose_receipt("read", "inventory")))
            self.assertEqual(ask("办公室都有哪些设备？"), "现场拒绝整房读取")
            self.assertEqual(model.invoke.call_args.args[0][0].content, "residential.request.purpose.v1\n{}")
            self.assertEqual(read.call_args.kwargs, {"all_devices": True})
            self.binding.write_text(json.dumps({"actor":"test-user","thread":"test-thread"}))
            read.return_value = "现场只读查询尚未接通"
            self.assertIn("尚未接通", ask("办公室都有哪些设备？"))
            self.assertEqual(model.invoke.call_count, count + 3)


    def test_individual_requests_follow_dgx_before_old_wire_commands(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        ns = self.route.__globals__
        policy = dict(actor="test-user", thread="test-thread", host="127.0.0.1", port=18770, service_key="fixture")
        self.binding.write_text(json.dumps(policy))
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        dispatch = Mock(return_value=ns["chat_reply"]("field result"))
        read = Mock(return_value="synthetic inventory")
        def ask(text, purpose, operation):
            decision = dict(mode="advice", model="home-decision-9b", executed=False, purpose=purpose,
                            operation=operation, inference_ms=7)
            model.invoke.return_value = AIMessage(content=json.dumps(decision))
            model.invoke.reset_mock()
            req = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id="raw-id")]})
            response = self.route(req).result[0].content
            model.invoke.assert_called_once()
            system, original = model.invoke.call_args.args[0]
            self.assertEqual(system.content, "residential.request.purpose.v1\n{}")
            self.assertEqual(original.content, text)
            return response
        with patch.dict(ns, read_status=read, request_lamp=dispatch):
            self.assertIn("保持", ask("打开办公室演示灯", "hold", "hold"))
            self.assertIn("请说明", ask("恢复办公室演示灯", "read", "primary_restore"))
            self.assertIn("synthetic inventory", ask("这间屋子究竟接了啥？", "read", "inventory"))
            self.assertIn("尚无", ask("撤回演示灯的改动", "undo_named", "primary_restore"))
            dispatch.assert_not_called()
            raw = "  劳驾点亮那盏展示用的灯。  "
            self.assertEqual(ask(raw, "operate", "primary_on"), "field result")
            self.assertEqual(dispatch.call_args.args[-1], "打开办公室演示灯")
            self.assertEqual(dispatch.call_args.kwargs["employee_text"], raw)
            self.binding.write_text(json.dumps({**policy, "room_lamp_control": False}))
            self.assertIn("尚未登记", ask(raw, "operate", "primary_on"))
            dispatch.assert_called_once()

    def test_legacy_reader_scores_entire_employee_message_before_any_legacy_command(self):
        from datetime import UTC, datetime
        from langchain_core.messages import AIMessage, HumanMessage
        from unittest.mock import Mock

        now = datetime.now(UTC).isoformat()
        self.binding.write_text(json.dumps({"actor": "test-user", "thread": "test-thread",
                                           "status": {"port": 18774}}))
        snap = {"devices": [{"label": "演示灯", "product_type": 3, "online": True,
                             "state": {"power": False}, "demo_lamp": True}], "observed_at": now}
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        answer = dict(mode="advice", executed=False, model="home-decision-9b", target="演示灯", action="read",
                      observed_at=now, inference_ms=2)
        model.invoke.return_value = AIMessage(content=json.dumps(answer))
        with patch.dict(self.route.__globals__, read_status=Mock(return_value=snap),
                        request_lamp=Mock(side_effect=AssertionError("read grant cannot write"))):
            for i, raw in enumerate(("查看办公室演示灯状态", "打开办公室演示灯", "恢复办公室演示灯",
                                     "请把办公室窗帘调到5%", "闭合办公室开关面板1第1路触点",
                                     "查看办公室设备状态", "灯目前亮没亮？")):
                req = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=raw, id=str(i))]})
                self.assertIn(now, self.route(req).result[0].content)
                self.assertEqual(model.invoke.call_count, i + 1)
                system, employee = model.invoke.call_args.args[0]
                self.assertEqual(employee.content, raw)
                self.assertEqual(json.loads(system.content.split("\n", 1)[1]), dict(snap, completed_power_changes=[], latest_change=None))

    def test_legacy_writer_scores_raw_before_dispatch_and_preserves_device_scope(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        policy = dict(actor="test-user", thread="test-thread", status={"port": 18774},
                      host="127.0.0.1", port=18770, service_key="fixture", room_batch_control=True)
        snapshot = dict(observed_at=datetime.now(UTC).isoformat(), devices=[
            dict(label="灯1", product_type=3, demo_lamp=True, online=True, state={"power": False}),
            dict(label="灯2", display_name="壁灯", product_type=3, online=True, state={"power": False})])
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        def turn(raw, target, action, *, changes=None, history=()):
            self.binding.write_text(json.dumps({**policy, **(changes or {})}))
            model.invoke.reset_mock()
            decision = dict(mode="advice", executed=False, observed_at=snapshot["observed_at"],
                            model="home-decision-9b", target=target, action=action, inference_ms=21)
            model.invoke.return_value = AIMessage(content=json.dumps(decision))
            req = SimpleNamespace(model=model, state={"messages": [*history, HumanMessage(content=raw, id="ask")]})
            response = self.route(req).result[0]
            model.invoke.assert_called_once()
            frame, original = model.invoke.call_args.args[0]
            self.assertEqual(original.content, raw)
            self.assertEqual(frame.content.split("\n", 1)[0], "residential.room.observation.v3")
            self.assertEqual(json.loads(frame.content.split("\n", 1)[1]), snapshot)
            return response.content

        ns = self.route.__globals__
        write = Mock(return_value=ns["chat_reply"]("fixture submitted"))
        old = AIMessage(content="已开", additional_kwargs={"office_lamp_restore_ref": "opened"})
        with patch.dict(ns, read_status=Mock(return_value=snapshot), request_lamp=write):
            for raw in ("打开办公室演示灯", "恢复办公室演示灯", "关闭办公室壁灯",
                        "把办公室窗帘调到5%", "闭合办公室开关面板3第2路触点"):
                self.assertIn("2 台已登记", turn(raw, "room", "list_devices"))
            self.assertIn("批量", turn("全开", "group", "turn_on"))
            self.assertIn("无法核实", turn("点亮壁灯", "灯2", "turn_on"))
            self.assertIn("未启用", turn("点亮主灯", "灯1", "turn_on", changes={"room_lamp_control": False}))
            write.assert_not_called()

            raw = "请把用来演示的那盏灯点亮吧"
            self.assertEqual(turn(raw, "灯1", "turn_on"), "fixture submitted")
            self.assertEqual(write.call_args.args[-1], "打开办公室演示灯")
            self.assertEqual(write.call_args.kwargs["employee_text"], raw)
            write.reset_mock()
            snapshot["devices"][0]["state"]["power"] = True
            self.assertIn("没有匹配", turn("撤回那次点灯", "灯1", "turn_off"))
            write.assert_not_called()
            self.assertEqual(turn("撤回那次点灯", "灯1", "turn_off", history=[old]), "fixture submitted")
            self.assertEqual(write.call_args.args[-1], "恢复办公室演示灯")
            self.assertEqual(write.call_args.kwargs["restore_reference"], "opened")
            write.reset_mock()
            snapshot["devices"][1]["demo_lamp"] = True
            self.assertIn("不唯一", turn("关回去", "灯1", "turn_off", history=[old]))
            write.assert_not_called()

    def test_compound_primary_power_uses_verified_room_score_after_a_fresh_read(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        ns = self.route.__globals__
        scores = importlib.import_module("office_middleware_test.lamp_score_receipt")
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"primary-fixture-key" * 3)
        policy = dict(actor="employee", thread="chat", web_score_key_file=str(key))
        row = dict(label="灯1", display_name="演示灯", demo_lamp=True)
        snapshot = dict(observed_at=datetime.now(UTC).isoformat(), devices=[row])
        scored = dict(mode="advice", model="home-decision-9b", action="warmer", executed=False,
                      same_lamp_open=True, inference_ms=18)
        command, raw = "打开办公室演示灯", "点亮演示灯，再调到2700K"
        field, read = Mock(), Mock(return_value=dict(online=True, power=False))
        with patch.dict(ns, request_lamp=field, read_status=read):
            def submit():
                return ns["open_scored_compound"](None, policy, "m", raw, [], command, snapshot, row, scored, True)
            submit()
            read.assert_called_once_with(policy, lamp_observation=True)
            kwargs = field.call_args.kwargs
            self.assertTrue(kwargs["recheck_open"])
            self.assertIs(kwargs["room_power"], False)
            self.assertEqual(kwargs["employee_text"], raw)
            ctx = scores.lamp_context("employee", "chat", "m", command)
            signed = scores.verify(key, kwargs["prepared_score"], ctx, False)
            self.assertEqual(signed["model_action"], "turn_on")
            field.reset_mock()
            read.return_value = dict(online=True, power=True)
            submit()
            field.assert_not_called()

    def test_legacy_named_score_is_bound_to_the_selected_handle_and_wire_action(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        ns = self.route.__globals__
        scores = importlib.import_module("office_middleware_test.lamp_score_receipt")
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"s" * 48)
        policy = dict(actor="employee", thread="chat", legacy_named_control=True, web_score_key_file=str(key))
        handle = "d" * 64
        binding = dict(bound=True, target_handle=handle)
        named = dict(name="壁灯", power=False, online=True, **binding)
        row = dict(label="灯2", product_type=3, display_name="壁灯", online=True, state={"power": False})
        snapshot = dict(observed_at=datetime.now(UTC).isoformat(), devices=[row], lamp_bindings={"壁灯": binding})
        scored = dict(mode="advice", model="home-decision-9b", action="turn_on", executed=False, inference_ms=18)
        field, read = Mock(), Mock(return_value=named)
        utterance = "让那盏壁灯亮起来吧"
        with patch.dict(ns, request_lamp=field, read_status=read):
            def submit():
                return ns["legacy_lamp_turn"](None, policy, "m", utterance, [], snapshot, row, scored, {})
            submit()
            args, kwargs = field.call_args
            self.assertEqual(args[-1], "打开办公室壁灯")
            self.assertEqual(kwargs["employee_text"], utterance)
            ctx = scores.lamp_context("employee", "chat", "m", args[-1], handle)
            signed = scores.verify_named(key, kwargs["prepared_score"], ctx, "壁灯")
            self.assertEqual((signed["model_action"], signed["power_before"]), ("turn_on", False))
            field.reset_mock()
            for wrong in ({"power": True}, {"target_handle": "a" * 64}, {"name": "另一盏灯"}, {"bound": False}):
                read.return_value = {**named, **wrong}
                submit()
            field.assert_not_called()

    def test_legacy_curtain_preserves_raw_text_for_site_scoring(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        ns = self.route.__globals__
        row = dict(label="窗帘1", product_type=6, online=True,
                   state=dict(position_percent=0, target_position_percent=0, travel_calibrated=True))
        snapshot = dict(devices=[row], observed_at=datetime.now(UTC).isoformat())
        policy = dict(curtain_control=True, legacy_field_transport=True)
        decision = dict(curtain_position=dict(before=0, goal=5))
        field = Mock()
        raw = "把帘子移到百分之五吧"
        with patch.dict(ns, request_curtain_position=field):
            ns["execute_room_curtain"](policy, "abc", raw, snapshot, row, decision)
            field.assert_called_once_with(policy, "abc", raw, 5, None)
            field.reset_mock()
            ns["execute_room_curtain"]({**policy, "curtain_positions": [10]}, "abc", raw, snapshot, row, decision)
            ns["execute_room_curtain"](policy, "abc", raw, snapshot, row, dict(curtain_position=dict(before=3, goal=5)))
            field.assert_not_called()

    def test_primary_only_reader_preserves_source_and_never_falls_back_on_denial(self):
        from datetime import UTC, datetime, timedelta

        paths = []
        status = 404
        sampled = datetime.now(UTC).isoformat()
        class Gateway(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                paths.append(self.path)
                code = 200 if self.path == "/lamp-status" else status
                result = json.dumps({"request_id": body["request_id"], "observed_at": sampled,
                                     "online": True, "power": False}).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(result)))
                self.end_headers()
                self.wfile.write(result)

            def log_message(self, *args):
                pass

        read = self.route.__globals__["read_status"]
        with HTTPServer(("127.0.0.1", 0), Gateway) as server:
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                policy = dict(actor="u", thread="t", legacy_primary_reader=True,
                              status=dict(host="127.0.0.1", port=server.server_port, service_key="test"))
                snap = read(policy, room=True, room_properties=True)
                self.assertEqual(paths, ["/room-property-observation", "/room-observation", "/lamp-status"])
                self.assertEqual(snap, {"primary_only": True, "observed_at": sampled, "devices": [
                    {"label": "办公室演示灯", "product_type": 3, "online": True, "demo_lamp": True,
                     "state": {"power": False}}]})
                paths.clear()
                status = 403
                self.assertIn("未接受", read(policy, room=True, room_properties=True))
                self.assertEqual(paths, ["/room-property-observation"])
                status = 404
                sampled = (datetime.now(UTC) - timedelta(minutes=2)).isoformat()
                self.assertIn("过期", read(policy, room=True))
            finally:
                server.shutdown()
                th.join()


    def test_inventory_uses_model_decision_and_only_authorized_gateway_rows(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        policy = {"actor": "test-user", "thread": "test-thread", "room_advice": True}
        self.binding.write_text(json.dumps(policy))
        text = "办公室都有哪些设备?"
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id="inventory")]})
        snapshot = {"observed_at": "2026-01-01T00:00:00Z", "devices": [
            {"label": "灯1", "display_name": "台灯", "product_type": 3, "online": False, "state": {}},
            {"label": "窗帘1", "product_type": 6, "online": True, "state": {}},
        ]}
        model.invoke.return_value = AIMessage(content=json.dumps({
            "mode": "advice", "model": "home-decision-9b", "observed_at": snapshot["observed_at"],
            "target": "room", "action": "list_devices", "inference_ms": 7, "executed": False,
            "devices": ["虚构设备"],
        }))
        read = Mock(side_effect=[snapshot, "现场拒绝查询"])
        write = Mock(side_effect=AssertionError("inventory must be read-only"))
        with patch.dict(self.route.__globals__, {"read_status": read, "request_lamp": write,
                        "move_curtain": write, "request_channel_change": write, "request_property": write}):
            reply = self.route(request).result[0].content
            self.assertIn("2 台", reply)
            self.assertIn("台灯（灯1）、窗帘1", reply)
            self.assertIn(snapshot["observed_at"], reply)
            self.assertNotIn("虚构设备", reply)
            self.assertEqual(self.route(request).result[0].content, "现场拒绝查询")
        self.assertEqual(model.invoke.call_count, 2)
        self.assertEqual(model.invoke.call_args_list[1].args[0][0].content, "residential.request.purpose.v1\n{}")
        system, user = model.invoke.call_args_list[0].args[0]
        self.assertEqual(system.content.split("\n", 1)[0], "residential.room.observation.v4")
        self.assertEqual(user.content, text)
        write.assert_not_called()

    def test_unavailable_room_still_scores_raw_text_without_device_state_or_dispatch(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage
        from types import SimpleNamespace

        g = self.route.__globals__
        unavailable = "现场读取暂不可用。"
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        read = Mock(return_value=unavailable)
        write = Mock(side_effect=AssertionError("No field command is possible without a snapshot"))
        cases = [
            ("先等等，别动它。", "hold", "hold", "暂缓"),
            ("这种设备怎么用？", "help", "help", unavailable),
            ("改写这句话。", "text", "text", "文字"),
            ("明天再执行。", "rule", "rule", "未来规则"),
            ("开灯。", "operate", "primary_on", unavailable),
            ("现在有哪些设备？", "read", "inventory", unavailable),
        ]
        with patch.dict(g, read_status=read, request_lamp=write, request_property=write, move_curtain=write):
            for raw, purpose, operation, expected in cases:
                with self.subTest(raw=raw):
                    model.invoke.reset_mock()
                    model.invoke.return_value = AIMessage(content=json.dumps(purpose_receipt(purpose, operation)))
                    reply = g["route_room"](SimpleNamespace(model=model), {}, raw, "unavailable", []).result[0]
                    self.assertIn(expected, reply.content)
                    model.invoke.assert_called_once()
                    system, user = model.invoke.call_args.args[0]
                    self.assertEqual((system.content, user.content), ("residential.request.purpose.v1\n{}", raw))
            self.assertEqual(read.call_count, len(cases))
            write.assert_not_called()

    def test_group_scoring_is_available_without_write_enrollment(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage

        ns = self.route.__globals__
        sample = {"devices": [{"label": "色温灯4", "display_name": "射灯", "product_type": 3,
                               "online": True, "state": {"power": False}}],
                  "observed_at": "2026-01-01T00:00:00Z"}
        text = "打开所有射灯"
        answer = {"mode": "advice", "model": "home-decision-9b", "executed": False,
                  "target": "group", "action": "turn_on", "group": "全部射灯", "members": ["色温灯4"],
                  "observed_at": sample["observed_at"], "inference_ms": 5}
        score = Mock(return_value=AIMessage(content=json.dumps(answer)))
        dispatch = Mock(side_effect=AssertionError("unenrolled batch"))
        with patch.dict(ns, {"registered_model": lambda *_: True, "read_status": Mock(return_value=sample),
                             "score_advice": score, "execute_room_batch": dispatch, "request_lamp": dispatch}):
            reply = ns["route_room"](object(), {}, text, "group-request", []).result[0].content
            self.assertEqual(score.call_args.args[2], text)
            self.assertTrue(score.call_args.args[1].startswith("residential.room.observation.v4\n"))
            self.assertIn("未启用批量控制", reply)
            self.assertNotIn("确认执行", reply)
            for confirm in ("确认执行", "确认批量 0123456789abcdef"):
                self.assertIn("未启用批量控制", ns["route_room"](object(), {}, confirm, "reply", []).result[0].content)
                self.assertEqual(score.call_args.args[2], confirm)
        self.assertEqual(score.call_count, 3)
        dispatch.assert_not_called()

    def test_room_schema_fallback_requires_explicit_legacy_response(self):
        from unittest.mock import Mock
        import httpx
        from langchain_core.messages import AIMessage
        from openai import BadRequestError

        ns = self.route.__globals__
        snap = {"devices": [], "observed_at": "2026-01-01T00:00:00Z"}
        legacy = "unsupported residential observation schema"
        final = AIMessage(content=json.dumps({"mode": "advice", "model": "home-decision-9b",
            "observed_at": snap["observed_at"], "executed": False, "inference_ms": 5,
            "target": "room", "action": "list_devices"}))
        cases = [
            (legacy, False, ["v4", "v3", "v2"], True),
            (legacy, True, ["v4", "v3"], False),
            ("invalid room receipt", False, ["v4"], False),
        ]
        for detail, enrolled, versions, supported in cases:
            with self.subTest(detail=detail, enrolled=enrolled):
                response = httpx.Response(400, request=httpx.Request("POST", "http://localhost/v1/chat/completions"))
                error = BadRequestError(detail, response=response, body={"message": detail})
                replies = [error] * (len(versions) - 1) + [final if supported else error]
                score = Mock(side_effect=replies)
                with patch.dict(ns, {"registered_model": lambda *_: True, "read_status": Mock(return_value=snap),
                                     "score_advice": score}):
                    reply = ns["route_room"](object(), {"room_batch_control": enrolled}, "查设备", "m", []).result[0]
                self.assertEqual(len(score.call_args_list), len(versions))
                for version, call in zip(versions, score.call_args_list):
                    schema, frame = call.args[1].split("\n", 1)
                    self.assertEqual(schema, "residential.room.observation." + version)
                    expected = dict(snap, latest_change=None, completed_power_changes=[]) if version == "v4" else snap
                    self.assertEqual(json.loads(frame), expected)
                    self.assertEqual(call.args[2], "查设备")
                self.assertIn("本次查到" if supported else "未取得", reply.content)

    def test_component_model_negotiates_empty_history_without_downgrading_a_power_receipt(self):
        import httpx
        from openai import BadRequestError
        from unittest.mock import Mock

        ns = self.route.__globals__
        snap = {"observed_at": "2026-12-11T01:00:00Z", "devices": []}
        raw = "  二号接点接通一下。 "
        final = SimpleNamespace(text=json.dumps(dict(mode="advice", model="home-decision-9b",
            observed_at=snap["observed_at"], executed=False, inference_ms=5, target="clarify", action="clarify")))
        response = httpx.Response(400, request=httpx.Request("POST", "http://localhost/v1/chat/completions"))
        detail = "unsupported residential observation schema"
        error = BadRequestError(detail, response=response, body={"message": detail})
        score = Mock(side_effect=[error, final])
        with patch.dict(ns, score_advice=score):
            ns["score_room"](object(), snap, raw, require_groups=True)
        first, second = [c.args[1].split("\n", 1) for c in score.call_args_list]
        self.assertEqual(first[0], "residential.room.observation.v4")
        self.assertEqual(json.loads(first[1]), dict(snap, completed_power_changes=[], latest_change=None))
        self.assertEqual(second[0], "residential.room.observation.v3")
        self.assertEqual(json.loads(second[1]), snap)
        self.assertEqual([c.args[2] for c in score.call_args_list], [raw, raw])
        for kwargs, rejected in [({"events": {}}, error), ({},
                BadRequestError("invalid observation", response=response, body={"message": "invalid observation"}))]:
            failed = Mock(side_effect=rejected)
            with patch.dict(ns, score_advice=failed), self.assertRaises(BadRequestError):
                ns["score_room"](object(), snap, raw, require_groups=True, **kwargs)
            failed.assert_called_once()

    def test_lamp_goal_negotiation_keeps_raw_text_and_registered_values(self):
        import httpx
        from openai import BadRequestError
        from unittest.mock import Mock

        ns = self.route.__globals__
        snap = {"observed_at": "2026-12-11T01:00:00Z", "devices": []}
        raw = "  先把阅读灯打开，再帮我设成4380 K。 "
        choices = {"灯1": "device_range", "灯2": [2700, 4000]}
        context = ns["room_capability_context"](
            {"property_control": True, "property_web_score_key_file": "fixture", "lamp_kelvin_choices": choices}, raw)
        detail = "unsupported residential observation schema"
        error = BadRequestError(detail, response=httpx.Response(400, request=httpx.Request("POST", "http://localhost")),
                                body={"message": detail})
        final = SimpleNamespace(text=json.dumps(dict(mode="advice", model="home-decision-9b", executed=False,
            observed_at=snap["observed_at"], inference_ms=5, action="keep", target="灯1")))
        for refusals, selected in ((1, "lamp_goals"), (2, "v5")):
            with self.subTest(selected=selected):
                score = Mock(side_effect=[error] * refusals + [final])
                with patch.dict(ns, score_advice=score):
                    decision = ns["score_room"](object(), snap, raw, require_groups=True, events={}, **context)
                self.assertEqual(decision["room_model_format"], selected)
                self.assertEqual(decision["compound_kelvin_supported"], selected == "lamp_goals")
                for call in score.call_args_list:
                    schema, encoded = call.args[1].split("\n", 1)
                    observation = json.loads(encoded)
                    self.assertEqual(call.args[2], raw)
                    self.assertEqual(observation["observed_at"], snap["observed_at"])
                    self.assertEqual(observation.get("lamp_kelvin_choices"),
                                     choices if schema == "residential.room.lamp_goals.v1" else None)

    def test_catalog_negotiates_kelvin_and_keeps_confirmation_on_the_reviewed_format(self):
        import httpx
        from openai import BadRequestError
        from unittest.mock import Mock

        ns = self.route.__globals__
        raw = "  把阅读灯点亮，想要的是 4380 K。  "
        snap = {"devices": [], "observed_at": "2026-12-14T01:00:00Z"}
        catalog = {"revision": "a" * 64, "scenes": [{"id": "end", "name": "离场", "description": "收工"}]}
        choices = {"灯1": "device_range"}
        kwargs = dict(require_groups=True, events={}, brightness={"step_pp": 10, "amounts": []},
                      kelvin_choices=choices, catalog=catalog)
        final = SimpleNamespace(text=json.dumps(dict(mode="advice", model="home-decision-9b", executed=False,
            observed_at=snap["observed_at"], inference_ms=1, target="灯1", action="keep")))
        response = httpx.Response(400, request=httpx.Request("POST", "http://localhost"))
        old = "expected a room observation and site scene catalog"
        def rejected(reason):
            return BadRequestError(reason, response=response, body={"message": reason})

        for outcomes, expected in (([final], "lamp_goals"), ([rejected(old), final], "v5")):
            score = Mock(side_effect=outcomes)
            with patch.dict(ns, score_advice=score):
                result = ns["score_room"](object(), snap, raw, **kwargs)
            self.assertEqual(result["room_model_format"], "scenes/" + expected)
            self.assertEqual(result["compound_kelvin_supported"], expected == "lamp_goals")
            for call in score.call_args_list:
                prefix, payload = call.args[1].split("\n", 1)
                frame = json.loads(payload)
                self.assertEqual((prefix, call.args[2], frame["catalog"]), ("residential.room.with_scenes.v1", raw, catalog))
                self.assertEqual(frame["room"].get("lamp_kelvin_choices"), choices if frame["room_schema"] == "lamp_goals" else None)
        for kwargs2, reason in (({}, "invalid Kelvin candidates for the observed room"),
                                ({"reviewed_format": "scenes/lamp_goals"}, old)):
            score = Mock(side_effect=rejected(reason))
            with patch.dict(ns, score_advice=score), self.assertRaises(BadRequestError):
                ns["score_room"](object(), snap, raw, **kwargs, **kwargs2)
            score.assert_called_once()

    def test_brightness_negotiation_preserves_employee_text_and_history_on_v4(self):
        import httpx
        from openai import BadRequestError
        from unittest.mock import Mock

        ns = self.route.__globals__
        snap = {"observed_at": "2026-12-11T01:00:00Z", "devices": []}
        raw = "  调亮五个点。 "
        context = {"step_pp": 10, "amounts": [{"literal": "五个点", "value": 5}]}
        final = SimpleNamespace(text=json.dumps(dict(mode="advice", model="home-decision-9b",
            observed_at=snap["observed_at"], executed=False, inference_ms=5, target="clarify", action="clarify")))
        response = httpx.Response(400, request=httpx.Request("POST", "http://localhost/v1/chat/completions"))
        for reason in ("unsupported residential observation schema", "invalid room brightness context"):
            error = BadRequestError(reason, response=response, body={"message": reason})
            score = Mock(side_effect=[error, error, final])
            with patch.dict(ns, score_advice=score):
                kwargs = dict(require_groups=True, events={}, latest=None, brightness=context)
                if reason == "invalid room brightness context":
                    with self.assertRaises(BadRequestError):
                        ns["score_room"](object(), snap, raw, **kwargs)
                    score.assert_called_once()
                    continue
                ns["score_room"](object(), snap, raw, **kwargs)
            self.assertEqual(len(score.call_args_list), 3)
            for call, schema in zip(score.call_args_list, ("v6", "v5", "v4")):
                header, body = call.args[1].split("\n", 1)
                self.assertEqual(header, "residential.room.observation." + schema)
                expected = dict(snap, latest_change=None, completed_power_changes=[])
                if schema in ("v6", "v5"):
                    expected["brightness_request"] = context
                self.assertEqual(json.loads(body), expected)
                self.assertEqual(call.args[2], raw)

    def test_room_protocol_reuse_preserves_raw_and_snapshot_and_rediscovers_upgrades(self):
        import httpx
        from openai import BadRequestError
        from unittest.mock import Mock

        ns = self.route.__globals__
        root = SimpleNamespace(base_url="http://localhost:18769/v1", api_key="synthetic")
        request = SimpleNamespace(model=SimpleNamespace(root_client=root, model_name="home-decision-9b"))
        snap = {"devices": [], "observed_at": "2026-12-11T01:00:00Z"}
        clock = Mock(return_value=100)
        response = httpx.Response(400, request=httpx.Request("POST", "http://localhost/v1/chat/completions"))
        refused = "unsupported residential observation schema"
        supported = {"v5"}
        seen = []

        def invoke(req, frame, raw):
            schema, observation = frame.split("\n", 1)
            version = schema.rsplit(".", 1)[1]
            self.assertIs(req, request)
            self.assertEqual(json.loads(observation)["observed_at"], snap["observed_at"])
            seen.append((version, raw))
            if version not in supported:
                raise BadRequestError(refused, response=response, body={"message": refused})
            return SimpleNamespace(text=json.dumps(dict(mode="advice", model="home-decision-9b", executed=False,
                inference_ms=3, target="room", action="list_devices", observed_at=snap["observed_at"])))

        def turn(raw, expected, **options):
            seen.clear()
            result = ns["score_room"](request, snap, raw, require_groups=True,
                brightness={"step_pp": 10, "amounts": []}, **options)
            self.assertEqual(seen, [(v, raw) for v in expected])
            self.assertEqual(result["compound_kelvin_supported"], expected[-1] == "v6")

        with patch.dict(ns, _ROOM_PROTOCOLS={}, score_advice=invoke), patch.object(ns["time"], "monotonic", clock):
            turn(" 第一条 ", ["v6", "v5"])
            snap["observed_at"] = "2026-12-11T01:00:09Z"
            turn(" 第二条 ", ["v5"])
            turn("带已执行动作的输入", ["v6", "v5"], events={})
            root.api_key = "another-test-tenant"
            turn("另一个租户", ["v6", "v5"])
            supported.add("v6")
            clock.return_value = 161
            turn("服务升级", ["v6"])
            # A provider can remove an old version even before the minute expires.
            supported.remove("v6")
            turn("重新协商", ["v6", "v5"])
            supported.clear()
            supported.add("v6")
            turn("热切换", ["v5", "v6"])
            seen.clear()
            error = BadRequestError("invalid snapshot", response=response, body={"message": "invalid snapshot"})
            invalid = Mock(side_effect=error)
            with patch.dict(ns, score_advice=invalid), self.assertRaises(BadRequestError):
                ns["score_room"](request, snap, " malformed ", require_groups=True,
                    brightness={"step_pp": 10, "amounts": []})
            invalid.assert_called_once()

    def test_model_read_is_rendered_even_when_the_message_quotes_a_field_command(self):
        from unittest.mock import Mock
        from langchain_core.messages import HumanMessage

        ns = self.route.__globals__
        row = dict(label="合成灯1", display_name="阅读灯", product_type=3, online=True,
                   state={"power": False, "color_temperature_kelvin": 4100})
        snap = dict(observed_at="2026-01-01T00:00:00+00:00", devices=[row])
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, property_control=True)
        self.binding.write_text(json.dumps(policy))
        score = Mock(return_value=dict(target=row["label"], action="read", inference_ms=3))
        field = Mock(side_effect=AssertionError("A read must not enter the field write branch"))
        for raw in ("打开阅读灯并将色温设为4500K之前，能先查一下这盏灯吗？",
                    "请把阅读灯的色温调到4500K"):
            with self.subTest(raw=raw), patch.dict(ns, registered_model=lambda *args: True,
                    read_status=Mock(return_value=snap), score_room=score,
                    request_property=field, open_with_kelvin=field, request_lamp=field):
                request = SimpleNamespace(state={"messages": [HumanMessage(content=raw, id="read")]})
                reply = self.route(request).result[0].content
                self.assertEqual(score.call_args.args[2], raw)
                self.assertIn(row["label"], reply)
                self.assertIn("4100", reply)
                self.assertIn(snap["observed_at"], reply)
                field.assert_not_called()

    def test_room_open_requires_the_bound_lamp_to_be_online_and_off(self):
        from unittest.mock import ANY, Mock
        from langchain_core.messages import AIMessage, HumanMessage

        namespace = self.route.__globals__
        text = "打开办公室的演示灯"
        lamp = dict(label="合成演示灯", product_type=3, online=True, demo_lamp=True, state={"power": False})
        other = {**lamp, "label": "合成旁灯"}
        other.pop("demo_lamp")
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        dispatch = Mock(return_value=namespace["chat_reply"]("field result"))
        snapshot = {"observed_at": "2026-01-01T00:00:00+00:00", "devices": [lamp, other]}
        policy = dict(actor="test-user", thread="test-thread", room_advice=True,
                      room_lamp_control=True, web_score_key_file="fixture")

        def check(utterance, target, action, settings):
            self.binding.write_text(json.dumps(settings))
            model.invoke.return_value = AIMessage(content=json.dumps(dict(
                model="home-decision-9b", mode="advice", observed_at=snapshot["observed_at"], executed=False,
                inference_ms=1, target=target, action=action,
            )))
            request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=utterance, id=secrets.token_hex(12))]})
            with patch.dict(namespace, {"read_status": Mock(return_value=snapshot), "request_lamp": dispatch}):
                reply = self.route(request)
            self.assertEqual(model.invoke.call_args.args[0][-1].content, utterance)
            return reply

        for utterance, target, action, settings in [
            (text, other["label"], "turn_on", policy),
            (text, lamp["label"], "keep", policy),
            ("明天六点打开办公室的演示灯", "future_rule", "future_rule", policy),
            ("明天六点打开办公室的演示灯", lamp["label"], "turn_on", policy),
            ("我有点累了", lamp["label"], "turn_on", policy),
            (text, lamp["label"], "turn_on", {**policy, "room_lamp_control": False}),
        ]:
            with self.subTest(text=utterance, target=target, action=action):
                check(utterance, target, action, settings)
                dispatch.assert_not_called()
        for changed in ({"online": False}, {"state": {"power": None}}, {"state": {"power": True}}):
            with self.subTest(changed=changed), patch.dict(lamp, changed):
                check(text, lamp["label"], "turn_on", policy)
                dispatch.assert_not_called()
        with patch.dict(other, demo_lamp=True):
            self.assertIn("与登记的演示灯不匹配", check(text, lamp["label"], "turn_on", policy).result[0].content)
            dispatch.assert_not_called()
        from datetime import datetime, timezone

        # A keep decision must report the same observed state for a literal
        # command, a paraphrase and a different registered lamp.
        old_sample = snapshot["observed_at"]
        for raw, selected in [(text, lamp), ("请把演示用的那盏灯点亮吧", lamp), ("让旁边那盏保持原样", other)]:
            for power in (True, False):
                now = datetime.now(timezone.utc).isoformat()
                with self.subTest(raw=raw, power=power), patch.dict(snapshot, observed_at=now), patch.dict(selected, state={"power": power}):
                    reply = check(raw, selected["label"], "keep", policy).result[0].content
                    self.assertIn(selected["label"] + ("当前开启" if power else "当前关闭"), reply)
                    self.assertIn("选择保持现状，本次没有写入", reply)
                    self.assertIn(now, reply)
                    dispatch.assert_not_called()
        for changed, when in [({"online": False}, datetime.now(timezone.utc).isoformat()),
                              ({"state": {"power": None}}, datetime.now(timezone.utc).isoformat()), ({}, old_sample)]:
            with patch.dict(snapshot, observed_at=when), patch.dict(lamp, changed):
                reply = check(text, lamp["label"], "keep", policy).result[0].content
                self.assertIn("当前开关状态未核实", reply)
                self.assertIn(when, reply)
                dispatch.assert_not_called()
        for settings, selected, changed, reason in [
            ({**policy, "room_lamp_control": False}, lamp, {}, "未启用演示灯写入"),
            ({**policy, "web_score_key_file": ""}, lamp, {}, "尚未配置写入所需的评分签名"),
            (policy, other, {}, "与登记的演示灯不匹配"),
            (policy, lamp, {"online": False}, "未确认在线"),
            (policy, lamp, {"state": {"power": None}}, "未取得有效开关读数"),
            (policy, lamp, {"state": {"power": True}}, "已经开启"),
        ]:
            with self.subTest(reason=reason), patch.dict(lamp, changed):
                reply = check(text, selected["label"], "turn_on", settings)
                self.assertIn(reason, reply.result[0].content)
                dispatch.assert_not_called()
        check(text, lamp["label"], "turn_on", policy)
        self.assertEqual(dispatch.call_args.args[3:], ([], text))
        self.assertTrue(dispatch.call_args.args[2])
        self.assertEqual(dispatch.call_args.kwargs, {"recheck_open": True, "room_power": None,
                                                    "timings": {"room_read": ANY, "room_model": ANY}})
        snapshot["observed_at"] = datetime.now(timezone.utc).isoformat()
        check(text, lamp["label"], "turn_on", policy)
        self.assertEqual(dispatch.call_args.kwargs, {"recheck_open": True, "room_power": False,
                                                    "timings": {"room_read": ANY, "room_model": ANY}})

    def test_fresh_primary_room_score_is_signed_only_after_independent_read_and_verified_before_post(self):
        from datetime import datetime, timezone
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage
        from office_middleware_test.lamp_score_receipt import lamp_context, verify

        key = self.binding.with_suffix(".key")
        key.write_bytes(b"fixture-signing-key" * 3)
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_lamp_control=True,
                      host="127.0.0.1", port=7, web_score_key_file=str(key), service_key="fixture")
        self.binding.write_text(json.dumps(policy))
        raw = "  打开办公室的演示灯  "
        stamp = datetime.now(timezone.utc).isoformat()
        row = dict(label="灯1", display_name="测试筒灯", demo_lamp=True, state={"power": False},
                   online=True, product_type=3)
        snapshot = dict(devices=[row], lamp_bindings={"测试筒灯": {"bound": True}}, observed_at=stamp)
        decision = dict(mode="advice", model="home-decision-9b", executed=False, target="灯1",
                        action="turn_on", observed_at=stamp, inference_ms=123)
        ns = self.route.__globals__
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        model.invoke.return_value = AIMessage(content=json.dumps(decision))
        accepted = None
        for index, fresh in enumerate(({"power": True, "online": True}, {"power": False, "online": None},
                      {"power": 0, "online": True}, {"power": False, "online": True})):
            message_id = f"primary-{index}"
            req = SimpleNamespace(state={"messages": [HumanMessage(content=raw, id=message_id)]}, model=model)
            with self.subTest(fresh=fresh):
                reads = Mock(side_effect=[snapshot, fresh])
                dispatch = Mock(return_value=ns["chat_reply"]("fixture"))
                with patch.dict(ns, read_status=reads, request_lamp=dispatch):
                    self.route(req)
                self.assertEqual(model.invoke.call_args.args[0][-1].content, raw)
                self.assertEqual(reads.call_count, 2)
                if fresh["online"] is True and fresh["power"] is False:
                    accepted = dispatch.call_args.kwargs["prepared_score"]
                    self.assertEqual(verify(key, accepted, lamp_context("test-user", "test-thread", message_id, raw.strip()),
                                            False)["inference_ms"], 123)
                else:
                    dispatch.assert_not_called()
        with patch.dict(ns, read_status=Mock(side_effect=AssertionError), request_lamp=Mock(side_effect=AssertionError)):
            self.assertIn("已受理", self.route(req).result[0].content)
        self.assertEqual(model.invoke.call_count, 4)
        for different, message in (({**accepted, "model_action": "turn_off"}, message_id), (accepted, "other")):
            with patch.object(ns["http"].client, "HTTPConnection") as conn:
                reply = ns["request_lamp"](req, policy, message, [], raw, recheck_open=True, room_power=False,
                                           prepared_score=different)
                self.assertIn("未发令", reply.result[0].content)
                conn.return_value.connect.assert_not_called()

    def test_bound_lamp_scores_the_original_request_while_checking_the_latest_power(self):
        from unittest.mock import Mock

        ns = self.route.__globals__
        self.binding.write_bytes(b"synthetic-test-key" * 2)
        policy = {"web_score_key_file": str(self.binding), "actor": "test-user", "thread": "test-room"}
        text = "打开办公室的演示灯"
        for reading, outcome in [({"online": True, "power": False}, "signed"),
                                 ({"online": True, "power": True}, "changed"),
                                 ("当前灯态未知", "unknown")]:
            with self.subTest(outcome=outcome):
                overlap = threading.Barrier(2, timeout=4)

                def read(settings, *, lamp_observation):
                    self.assertIs(settings, policy)
                    self.assertIs(lamp_observation, True)
                    overlap.wait()
                    return reading

                def score(request, frame, utterance):
                    self.assertEqual(utterance, text)
                    schema, body = frame.split("\n", 1)
                    self.assertEqual(schema, "residential.lamp.observation.v1")
                    self.assertEqual(json.loads(body), {"online": True, "power": False})
                    overlap.wait()
                    return SimpleNamespace(text=json.dumps(dict(mode="advice", executed=False, power_before=False,
                                                                model="home-decision-9b", model_action="turn_on",
                                                                inference_ms=1)))

                with patch.dict(ns, {"registered_model": Mock(return_value=True), "read_status": read,
                                     "score_advice": score}):
                    timings = {}
                    result = ns["web_lamp_score"](object(), policy, "message", text, room_power=False, timings=timings)
                self.assertEqual(set(timings), {"lamp_read", "lamp_model"})
                self.assertTrue(all(type(ms) is int and ms >= 0 for ms in timings.values()))
                if outcome == "signed":
                    self.assertIn("signature", result)
                elif outcome == "changed":
                    self.assertIn("状态已变化", result)
                else:
                    self.assertEqual(result, reading)

    def test_group_member_models_receive_employee_words_and_field_commands_keep_the_member_binding(self):
        from unittest.mock import Mock

        ns = self.route.__globals__
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic-score-key" * 2)
        policy = dict(actor="employee", thread="room", web_score_key_file=str(key), channel_control=True)
        raw = "请把这个屋里同类的设备全关掉"
        lamp_cmd = "关闭办公室灯带1"
        named = dict(name="灯带1", power=True, target_handle="f" * 64)
        common = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=2)
        capture = Mock(return_value=SimpleNamespace(text=json.dumps({
            **common, "model_action": "turn_off", "lamp_name": named["name"], "power_before": True,
        })))
        field = Mock(return_value="模拟现场回执")
        with patch.dict(ns, registered_model=lambda *_: True, score_advice=capture, request_channel_change=field):
            signed = ns["web_lamp_score"](object(), policy, "lamp-child", lamp_cmd, named, employee_text=raw)
            _, frame, utterance = capture.call_args.args
            self.assertEqual(utterance, raw)
            self.assertEqual(json.loads(frame.split("\n", 1)[1])["lamp_name"], named["name"])
            from office_middleware_test.lamp_score_receipt import lamp_context, verify_named
            context = lamp_context("employee", "room", "lamp-child", lamp_cmd, named["target_handle"])
            self.assertEqual(verify_named(key, signed, context, named["name"])["model_action"], "turn_off")

            capture.return_value = SimpleNamespace(text=json.dumps({
                **common, "model_action": "open_contact", "device_kind": "panel_channel",
                "device_index": 3, "channel": 2, "online": True, "contact_closed": True,
            }))
            reply = ns["score_channel_target"](object(), policy, raw, "panel-child", "开关面板3",
                                               "开关面板", 3, 2, False, closed=True, reviewed_member=True)
            self.assertEqual(reply, "模拟现场回执")
            _, frame, utterance = capture.call_args.args
            self.assertEqual(utterance, raw)
            self.assertEqual(json.loads(frame.split("\n", 1)[1])["channel"], 2)
            self.assertEqual(field.call_args.args[1:6], ("panel-child", raw, "开关面板3", 2, False))
            self.assertIs(field.call_args.args[-1]["goal_closed"], False)

    def test_batch_keeps_member_failure_reason_and_stops_before_second_device(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage
        from office_middleware_test import room_batch

        ns = self.route.__globals__
        policy = dict(actor="test-user", thread="test-thread", room_named_lamp_control=True,
                      room_batch_control=True, web_score_key_file="fixture")
        rows = [dict(label=f"灯{i}", display_name=f"灯带{i}", product_type=3,
                     online=True, state={"power": False}) for i in (1, 2)]
        bindings = {r["display_name"]: dict(bound=True, target_handle=str(i)*64) for i,r in enumerate(rows)}
        snapshot = dict(devices=rows, observed_at=datetime.now(UTC).isoformat(), lamp_bindings=bindings)
        plan = dict(text="点亮这两盏灯", group="全部灯带", action="turn_on",
                    members=[dict(label=r["label"], name=r["display_name"]) for r in rows],
                    lamp_handles={n:b["target_handle"] for n,b in bindings.items()})
        for status, expected in (("action_held", "单项模型动作与清单不一致"),
                                 ("field_forbidden", "HTTP 403"), ("unverified", "未取得与该项匹配的现场回执")):
            def member(_request, _policy, child, *_args, **_kw):
                metadata = {}
                if status == "field_forbidden":
                    metadata["office_batch_failure"] = status
                    content = "拒绝"
                else:
                    result = dict(message=child if status == "action_held" else "unrelated", status="action_held",
                                  executed=False)
                    content = "单项结果\n\n" + json.dumps(result)
                return SimpleNamespace(result=[AIMessage(content=content, response_metadata=metadata)])

            call = Mock(side_effect=member)
            with self.subTest(status=status), patch.dict(ns, read_status=Mock(return_value=snapshot), request_lamp=call):
                reply = ns["execute_room_batch"](object(), policy, status, [], reviewed_plan=plan)
                self.assertIn(expected, reply.result[0].content)
                timing = reply.result[0].response_metadata["office_batch_timing"]
                self.assertEqual(timing["verified_writes"], 0)
                self.assertNotIn("first_verified_write_ms", timing)
                self.assertNotIn("last_verified_write_ms", timing)
                self.assertIn("其余 1 项未发送", reply.result[0].content)
                call.assert_called_once()
                db = room_batch.database()
                try:
                    row = db.execute("SELECT i.data FROM batch_items i JOIN batches b ON b.code=i.code "
                                     "WHERE b.source=? AND b.state='requires_review'", (status,)).fetchone()
                    self.assertEqual(json.loads(row[0])["status"], status)
                finally:
                    db.close()

    def test_confirmed_room_power_checks_new_score_and_skips_satisfied_members(self):
        from datetime import datetime, timezone
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage
        from office_middleware_test.lamp_score_receipt import lamp_context, verify_named

        ns = self.route.__globals__
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic field scoring key" * 2)
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        policy = dict(actor="employee", thread="room", room_batch_control=True, room_named_lamp_control=True,
                      web_score_key_file=str(key))
        raw = "请把这两盏灯一起点亮"
        rows = [dict(label=f"灯{i}", display_name=f"壁灯{i}", product_type=3, online=True, state={"power": i == 2})
                for i in (1, 2)]
        targets = [dict(label=row["label"], name=row["display_name"]) for row in rows]
        handles = {m["name"]: str(i) * 64 for i, m in enumerate(targets)}
        room = dict(devices=rows, observed_at=datetime.now(timezone.utc).isoformat(),
                    lamp_bindings={n: dict(target_handle=h, bound=True) for n, h in handles.items()})
        plan = dict(text=raw, group="全部灯具", action="turn_on", members=targets, lamp_handles=handles,
                    decision_source="room")
        result = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=41,
                      observed_at=room["observed_at"], group=plan["group"], target="group", action=plan["action"],
                      members=[m["label"] for m in reversed(targets)])

        def device(_request, _policy, child, history, cmd, **kw):
            self.assertEqual(kw["employee_text"], raw)
            target = kw["room_named"]
            self.assertEqual(target["name"], "壁灯1")
            signed = verify_named(key, kw["prepared_score"],
                                  lamp_context("employee", "room", child, cmd, target["target_handle"]), target["name"])
            self.assertEqual((signed["power_before"], signed["model_action"], signed["inference_ms"]),
                             (False, "turn_on", 41))
            return ns["chat_reply"](json.dumps(dict(message=child, status="applied", executed=True, gateway_ack=True)))

        field = Mock(side_effect=device)
        with patch.dict(ns, read_status=Mock(return_value=room), request_lamp=field):
            for case, changed in (("opposite", {"action": "turn_off"}), ("fewer", {"members": ["灯1"]}),
                                  ("different-sample", {"observed_at": "other"}), ("valid", {})):
                with self.subTest(case=case):
                    model.invoke.return_value = AIMessage(content=json.dumps({**result, **changed}))
                    message = ns["execute_room_batch"](SimpleNamespace(model=model), policy, case, [],
                                                       reviewed_plan=plan).result[0]
                    reply = message.content
                    system, user = model.invoke.call_args.args[0]
                    self.assertEqual(user.content, raw)
                    self.assertEqual(json.loads(system.content.split("\n", 1)[1])["devices"], rows)
                    if case == "valid":
                        self.assertIn("壁灯1 · 网关已确认并读回", reply)
                        self.assertIn("壁灯2 · 已是目标状态", reply)
                        timing = message.response_metadata["office_batch_timing"]
                        self.assertEqual(timing["verified_writes"], 1)
                        self.assertEqual(timing["first_verified_write_ms"], timing["last_verified_write_ms"])
                        self.assertLessEqual(timing["room_score_ms"], timing["first_verified_write_ms"])
                        self.assertLessEqual(timing["last_verified_write_ms"], timing["total_ms"])
                        self.assertEqual(message.response_metadata["office_batch_score"], {
                            "source": "reviewed_room", "model": "home-decision-9b", "inference_ms": 41,
                            "observed_at": room["observed_at"], "selected_members": 2})
                        field.assert_called_once()
                    else:
                        self.assertIn("整批未发送", reply)
                        field.assert_not_called()
            ns["execute_room_batch"](SimpleNamespace(model=model), policy, "valid", [], reviewed_plan=plan)
            self.assertEqual(model.invoke.call_count, 4)
            field.assert_called_once()

            # A room-history proposal must recheck the original employee text on the same schema.
            event = {"label": "灯2", "before": False, "after": True}
            with patch.dict(ns, current_room_history=Mock(return_value=({"灯2": ("former", event)}, "灯2"))):
                reply = ns["execute_room_batch"](SimpleNamespace(model=model), policy, "history-case", [],
                                                 reviewed_plan={**plan, "room_history": True}).result[0]
            self.assertEqual(reply.response_metadata["office_batch_score"]["selected_members"], 2)
            self.assertEqual(field.call_count, 2)
            system, user = model.invoke.call_args.args[0]
            version, body = system.content.split("\n", 1)
            self.assertEqual(version, "residential.room.observation.v4")
            self.assertEqual(user.content, raw)
            self.assertEqual(json.loads(body)["completed_power_changes"], [event])
            self.assertEqual(json.loads(body)["latest_change"], "灯2")


        # A reviewed v5 proposal keeps its original format even when the usual
        # protocol order would prefer v6 (or fall back to v4 on an older worker).
        import httpx
        from openai import BadRequestError

        typed_policy = {**policy, "property_control": True, "property_web_score_key_file": str(key),
                        "brightness_step_pp": 5}
        typed_plan = {**plan, "room_model_format": "v5"}
        response = httpx.Response(400, request=httpx.Request("POST", "http://localhost/v1/chat/completions"))
        refused = "unsupported residential observation schema"
        reject = BadRequestError(refused, response=response, body={"message": refused})
        for stage in ("accepted", "provider_changed", "capabilities_changed"):
            with self.subTest(stage=stage), patch.dict(ns, read_status=Mock(return_value=room), request_lamp=field):
                model.invoke.reset_mock()
                field.reset_mock()
                model.invoke.side_effect = reject if stage == "provider_changed" else None
                model.invoke.return_value = AIMessage(content=json.dumps(result))
                selected_policy = policy if stage == "capabilities_changed" else typed_policy
                reply = ns["execute_room_batch"](SimpleNamespace(model=model), selected_policy, stage, [],
                                                  reviewed_plan=typed_plan).result[0]
                if stage == "capabilities_changed":
                    model.invoke.assert_not_called()
                else:
                    model.invoke.assert_called_once()
                    system, user = model.invoke.call_args.args[0]
                    schema, body = system.content.split("\n", 1)
                    self.assertEqual(schema, "residential.room.observation.v5")
                    self.assertEqual(json.loads(body)["brightness_request"], {"step_pp": 5, "amounts": []})
                    self.assertEqual(user.content, raw)
                if stage == "accepted":
                    field.assert_called_once()
                    self.assertEqual(reply.response_metadata["office_batch_timing"]["verified_writes"], 1)
                else:
                    field.assert_not_called()
                    self.assertIn("整批未发送", reply.content)

    def test_room_batch_rechecks_once_if_first_score_expires_before_any_write(self):
        from datetime import datetime, timedelta, timezone
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage

        ns = self.route.__globals__
        base = datetime.now(timezone.utc)
        clock = Mock(wraps=datetime)
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic field scoring key" * 2)
        policy = dict(actor="employee", thread="room", room_named_lamp_control=True, web_score_key_file=str(key))
        targets = [dict(label=f"灯{i}", name=f"壁灯{i}") for i in (1, 2)]
        handles = {row["name"]: str(i) * 64 for i, row in enumerate(targets)}
        raw = "请把两盏壁灯都打开。"
        plan = dict(text=raw, action="turn_on", group="全部灯具", members=targets, lamp_handles=handles,
                    decision_source="room")

        for case, expected_reads, expected_scores, expected_writes in (
            ("changed_state", 3, 2, ["壁灯2"]), ("new_binding", 2, 1, []),
            ("new_decision", 2, 2, []), ("still_slow", 2, 2, []),
            ("stale_after_write", 1, 1, ["壁灯1"]),
        ):
            with self.subTest(case=case):
                now = base
                reads, scores, sent = [], [], []

                def read(policy, **options):
                    self.assertEqual(options, {"room": True, "room_properties": True})
                    second = bool(reads)
                    stamp = now.isoformat()
                    bindings = {name: dict(bound=True, target_handle=h) for name, h in handles.items()}
                    if second and case == "new_binding":
                        bindings["壁灯1"]["target_handle"] = "b" * 64
                    rows = [dict(label=m["label"], display_name=m["name"], product_type=3, online=True,
                                 state={"power": m["name"] in sent or (second and case == "changed_state" and i == 0)})
                            for i, m in enumerate(targets)]
                    reads.append(stamp)
                    return dict(observed_at=stamp, devices=rows, lamp_bindings=bindings)

                def score(messages, **kwargs):
                    nonlocal now
                    frame, user = messages
                    data = json.loads(frame.content.split("\n", 1)[1])
                    self.assertEqual(user.content, raw)
                    self.assertEqual(data["observed_at"], reads[-1])
                    second = bool(scores)
                    action = "turn_off" if second and case == "new_decision" else "turn_on"
                    scores.append(data["observed_at"])
                    if (not second and case != "stale_after_write") or case == "still_slow":
                        now += timedelta(seconds=31)
                    result = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=1,
                                  observed_at=data["observed_at"], target="group", group="全部灯具",
                                  action=action, members=[m["label"] for m in targets])
                    return AIMessage(content=json.dumps(result))

                def send(_request, _policy, child, history, cmd, **kw):
                    nonlocal now
                    sent.append(kw["room_named"]["name"])
                    now += timedelta(milliseconds=1)
                    if case == "stale_after_write":
                        now += timedelta(seconds=31)
                    return ns["chat_reply"](json.dumps(dict(message=child, status="applied",
                                                            executed=True, gateway_ack=True)))

                clock.now.side_effect = lambda tz: now
                model.invoke.side_effect = score
                with patch.dict(ns, datetime=clock, read_status=read, request_lamp=send):
                    args = (SimpleNamespace(model=model), policy, case, [])
                    reply = ns["execute_room_batch"](*args, reviewed_plan=plan).result[0]
                    repeated = ns["execute_room_batch"](*args, reviewed_plan=plan).result[0]
                self.assertEqual((len(reads), len(scores), sent), (expected_reads, expected_scores, expected_writes))
                self.assertEqual(reply.response_metadata["office_batch_timing"]["verified_writes"], len(sent))
                self.assertIn("已处理", repeated.content)
                if expected_reads >= 2:
                    self.assertGreater(reads[1], reads[0])
                if case == "changed_state":
                    self.assertIn("壁灯1 · 已是目标状态", reply.content)
                if case == "stale_after_write":
                    self.assertIn("停止后续项目", reply.content)

    def test_excluded_lamp_cannot_reappear_as_a_selected_group_member(self):
        from office_middleware_test.room_batch import members

        rows = [dict(label=f"灯{i}", display_name=f"壁灯{i}", product_type=3, online=True, state={"power": True})
                for i in (1, 2, 3, 4)]
        policy = {"room_named_lamp_control": True}
        decision = {"group": "保留壁灯2", "action": "turn_off", "members": ["灯1", "灯3", "灯4"]}
        self.assertEqual([m["label"] for m in members(decision, {"devices": rows}, policy)], decision["members"])
        for invalid in [dict(members=["灯1", "灯2", "灯3", "灯4"]), dict(members=["灯1", "灯4"]),
                        dict(group="保留未知"), dict(group="保留")]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                members({**decision, **invalid}, {"devices": rows}, policy)
        rows[0]["display_name"] = rows[1]["display_name"]
        with self.assertRaises(ValueError):
            members(decision, {"devices": rows}, policy)

    def test_group_scores_legacy_confirmation_text_and_preserves_historical_restore_references(self):
        from contextlib import closing
        from datetime import datetime, timezone
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        root = Path(__file__).resolve().parents[1] / "plugins/office-lamp"
        spec = importlib.util.spec_from_file_location("office_batch_test", root / "main.py",
                                                      submodule_search_locations=[str(root)])
        mod = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: mod}))
        spec.loader.exec_module(mod)
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(self.binding.parent)}))
        policy = dict(actor="employee", thread="room", room_batch_control=True, room_lamp_control=True,
                      room_named_lamp_control=True, web_score_key_file="fixture")
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        request = SimpleNamespace(model=model)
        rows = [dict(product_type=3, label=f"灯{i}", display_name=f"灯带{i}", online=True,
                     state={"power": False}) for i in (1, 2)]
        bindings = {r["display_name"]: {"bound": True, "target_handle": str(i) * 64} for i,r in enumerate(rows)}
        snap = dict(observed_at=datetime.now(timezone.utc).isoformat(), devices=rows, lamp_bindings=bindings)
        read = Mock(return_value=snap)
        calls = []

        def device(_request, _policy, child, _history, command, *, restore_reference=None, room_named=None,
                   employee_text=None, prepared_score=None, after_submit=None):
            name = command.split("办公室")[1]
            goal = command.startswith("打开")
            self.assertEqual(employee_text, "打开办公室所有灯带" if goal else "关闭办公室所有灯带")
            if goal:
                self.assertEqual(room_named, {**bindings[name], "name": name, "power": False, "online": True})
            else:
                self.assertIsNone(room_named)
            calls.append((name, child, restore_reference))
            next(r for r in rows if r["display_name"] == name)["state"]["power"] = goal
            item = dict(message=child, status="applied" if goal else "restored", executed=True, gateway_ack=True,
                        lamp_name=name, target_handle=bindings[name]["target_handle"])
            if goal:
                item["restore_ref"] = child
            return mod.chat_reply("现场回执\n\n" + json.dumps(item))

        batch = importlib.import_module(spec.name + ".room_batch")

        def propose(text, goal, message):
            result = dict(mode="advice", executed=False, observed_at=snap["observed_at"], model="home-decision-9b",
                          inference_ms=1, target="group", action="turn_on" if goal else "turn_off", group="全部灯带",
                          members=[r["label"] for r in rows])
            model.invoke.return_value = AIMessage(content=json.dumps(result))
            reply = mod.route_room(request, policy, text, message, []).result[0].content
            system, user = model.invoke.call_args.args[0]
            self.assertEqual(user.content, text)
            self.assertTrue(system.content.startswith("residential.room.observation.v4\n"))
            self.assertNotIn("target_handle", system.content)
            self.assertIn("灯带1、灯带2", reply)
            self.assertNotIn("确认批量", reply)
            self.assertNotIn("确认执行", reply)
            return dict(text=text, action=result["action"], group=result["group"],
                        members=batch.members(result, snap, policy),
                        lamp_handles={name: item["target_handle"] for name, item in bindings.items()})

        with patch.object(mod, "read_status", read), patch.object(mod, "request_lamp", device):
            original_text = "打开办公室所有灯带"
            plan = propose(original_text, True, "open-all")
            self.assertEqual(calls, [])
            previous = HumanMessage(content=original_text, id="old-proposal")
            with closing(batch.database()) as db:
                code, old_plan = legacy_batch(db, policy, previous.id, original_text, plan, plan["members"])
            old_preview = AIMessage(content=batch.preview(code, old_plan))
            for incoming in ("确认执行", "确认批量 " + code):
                for thread in (policy["thread"], "other"):
                    before = model.invoke.call_count
                    reply = mod.route_room(request, {**policy, "thread": thread}, incoming, secrets.token_hex(12),
                                           [previous, old_preview]).result[0].content
                    self.assertEqual(model.invoke.call_count, before + 1)
                    system, user = model.invoke.call_args.args[0]
                    self.assertTrue(system.content.startswith("residential.room.observation.v4\n"))
                    self.assertEqual(user.content, incoming)
                    self.assertIn("预览", reply)
            self.assertEqual(calls, [])
            with closing(batch.database()) as db:
                self.assertEqual(db.execute("SELECT state FROM batches WHERE code=?", (code,)).fetchone()[0], "pending")

            # A real native card is exercised in the following graph test. Here check its
            # execution receipts through both the current and the historical chat formats.
            message = mod.execute_room_batch(request, policy, "native-open", [], reviewed_plan=plan).result[0]
            self.assertEqual(message.content.count("网关已确认并读回"), 2)
            timing = message.response_metadata["office_batch_timing"]
            self.assertEqual(timing["verified_writes"], 2)
            self.assertLessEqual(timing["first_verified_write_ms"], timing["last_verified_write_ms"])
            self.assertLessEqual(timing["last_verified_write_ms"], timing["total_ms"])
            original = {name: child for name, child, _ in calls}
            with closing(batch.database()) as db:
                batch_code = db.execute("SELECT code FROM batches WHERE source='native-open'").fetchone()[0]
                historical_reply = AIMessage(content=batch.preview(batch_code, old_plan))
                history = [HumanMessage(content=original_text, id="native-open"), historical_reply,
                           HumanMessage(content="确认执行")]
                for name, item in bindings.items():
                    self.assertEqual(mod.named_restore_ref(history, db, batch, policy, name, item["target_handle"]),
                                     original[name])
            close = propose("关闭办公室所有灯带", False, "close-all")
            with patch.object(mod, "room_sample_current", return_value=False):
                out = mod.execute_room_batch(request, policy, "native-close", history, reviewed_plan=close).result[0].content
            self.assertEqual(out.count("网关已确认并读回"), 2)
            self.assertEqual({name: ref for name, _, ref in calls[2:]}, original)
            self.assertFalse(any(r["state"]["power"] for r in rows))
            rows[1]["online"] = False
            out = mod.execute_room_batch(request, policy, "offline-member", [], reviewed_plan=plan).result[0].content
            self.assertIn("整批未发送", out)
            self.assertEqual(len(calls), 4)

    def test_native_direct_group_requires_matching_independent_goals_and_current_grant(self):
        from datetime import UTC, datetime
        from copy import deepcopy
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, MessagesState, StateGraph

        ns = self.route.__globals__
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"a" * 48)
        names = ["灯带1", "筒灯", "灯带2"]
        labels = ["灯1", "灯2", "灯3"]
        handles = {n: str(i+1)*64 for i,n in enumerate(names)}
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_batch_control=True,
                      room_named_lamp_control=True, web_score_key_file=str(key))
        policy["direct_group_power"] = {**{k:policy[k] for k in ("actor","thread")},
                                        "lamps":dict(zip(labels, handles.values(), strict=True))}
        for case in ("operate", "separate-from-booking", "time-reply", "missing-target", "missing-preserved", "partial-scope",
                     "help", "hold", "rule", "text", "read", "different-thread", "new-handle", "rescoped",
                     "revoked", "legacy", "wrong-direction", "included-extra", "unavailable", "stale", "noop-right", "noop-wrong"):
            with self.subTest(case=case):
                current = deepcopy(policy)
                context = Mock()
                prior = []
                should_write = case in ("operate", "separate-from-booking")
                if case in ("separate-from-booking", "time-reply"):
                    current["scene_booking"] = {"timezone": "Asia/Shanghai", "mentor_model": "local/mentor"}
                    current["registered_scenes"] = [
                        dict(id="leave", name="闭馆测试", description="合成场景", steps=[], revision="a"*64)]
                    pending = dict(owner=[policy["actor"], policy["thread"]], zone="Asia/Shanghai",
                                   catalog=ns["office_booking"].catalog(current)["revision"],
                                   original="明天七点闭馆", operation="add_run", target="leave",
                                   snapshot="{}", times=["07:00", "19:00"])
                    prior.append(AIMessage(content="请选时间", additional_kwargs={"office_booking_time":pending}))
                    mentor = context.model_factory.get_chat_model.return_value
                    call = (dict(name="select_time", args={"position":2}, id="time") if case == "time-reply"
                            else dict(name="new_request", args={}, id="new"))
                    mentor.bind_tools.return_value.invoke.return_value = AIMessage(content="", tool_calls=[call])
                if case == "different-thread":
                    current["direct_group_power"]["thread"] = "previous-thread"
                self.binding.write_text(json.dumps(current))
                raw = {"time-reply":"下午七点", "help":"怎么关掉两条灯带？", "text":"写一句关闭两条灯带的说明", "rule":"明天关这两条灯带",
                       "hold":"不要关灯带", "read":"两条灯带都关了吗？"}.get(case, "把两条灯带都关掉")
                power = dict.fromkeys(names, not case.startswith("noop-"))
                def room(*args, **kwargs):
                    rows = [dict(label=l, display_name=n, product_type=3, online=True, state={"power":power[n]})
                            for l,n in zip(labels,names)]
                    bindings = {n:{"bound":True,"target_handle":h} for n,h in handles.items()}
                    if case == "new-handle":
                        bindings[names[0]]["target_handle"] = "e"*64
                    return dict(devices=rows, observed_at=datetime.now(UTC).isoformat(), absolute_lamp_power=True,
                                group_lamp_power=case != "legacy", lamp_bindings=bindings)
                model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
                frames = []
                def score(inputs, **opts):
                    system,user = inputs
                    self.assertEqual(user.content,raw)
                    kind,s = system.content.split("\n",1)
                    frames.append(kind)
                    if kind == "residential.room.group_power_plan.v1":
                        observation = json.loads(s)
                        self.assertEqual(set(observation), {"lamps","observed_at"})
                        self.assertEqual({(x["label"], x["name"]) for x in observation["lamps"]}, set(zip(labels, names)))
                        goals = dict(zip(labels, ("off","keep","off"), strict=True))
                        if case in ("wrong-direction", "noop-wrong"):
                            goals = {k: ("on" if v == "off" else v) for k,v in goals.items()}
                        elif case == "included-extra":
                            goals[labels[1]] = "off"
                        elif case == "missing-target":
                            del goals[labels[2]]
                        elif case == "missing-preserved":
                            del goals[labels[1]]
                        elif case == "partial-scope":
                            goals[labels[2]] = "keep"
                        elif case == "unavailable":
                            raise OSError("Verifier unavailable")
                        data = dict(schema=kind, mode="advice", model="home-decision-9b", executed=False,
                                    scope="immediate" if case not in ("help","hold","text","rule","read") else "other",
                                    observed_at="" if case == "stale" else observation["observed_at"], goals=goals)
                    else:
                        self.assertTrue(kind.startswith("residential.room."))
                        second = len(frames)>1
                        if case == "operate":
                            expected = {"group_review_ref": "d" * 32} if second else None
                            self.assertEqual(opts.get("extra_body"), expected)
                        if second and case == "revoked":
                            self.binding.write_text(json.dumps({**current, "direct_group_power":None}))
                        wide = second and case == "rescoped"
                        observation = json.loads(s)
                        if prior:
                            self.assertEqual(kind, "residential.room.with_scenes.v1")
                            self.assertEqual(observation["catalog"]["revision"], pending["catalog"])
                            observation = observation["room"]
                        data = dict(mode="advice", executed=False, model="home-decision-9b", inference_ms=2,
                                    observed_at=observation["observed_at"], target="group", action="turn_off",
                                    group="全部灯具" if wide else "全部灯带", members=labels if wide else labels[::2])
                        if case == "operate" and not second:
                            data["group_review_ref"] = "d" * 32
                    return AIMessage(content=json.dumps(data))
                model.invoke.side_effect = score
                def dispatch(_policy, _code, text, members, advice):
                    self.assertEqual(text,raw)
                    self.assertEqual([m["name"] for m in members], names[::2])
                    for m in members:
                        self.assertEqual(m["handle"], handles[m["name"]])
                        power[m["name"]] = False
                    return [dict(message=m["message"],status="power_observed") for m in members]
                packet = Mock(side_effect=dispatch)
                graph = StateGraph(MessagesState)
                graph.add_node("room", lambda state: {"messages":self.route(
                    SimpleNamespace(model=model, state=state), booking_context=context).result})
                graph.add_edge(START, "room")
                graph.add_edge("room", END)
                app = graph.compile(checkpointer=InMemorySaver())
                cfg={"configurable":{"thread_id":case}}
                msg=HumanMessage(content=raw,id=case)
                with patch.dict(ns, read_status=room, dispatch_lamp_group=packet):
                    if case == "time-reply":
                        # Even a plausible two-lamp proposal must not consume a reply to a time question.
                        request = SimpleNamespace(model=model, state={"messages":[*prior, msg]})
                        answer = self.route(request, booking_context=context)
                        self.assertIsInstance(answer, ns["office_booking"].BookingTurn)
                        self.assertEqual(answer.time_reply[0]["function"]["name"], "select_time")
                        self.assertEqual(frames, ["residential.room.with_scenes.v1"])
                        packet.assert_not_called()
                        continue
                    out=app.invoke({"messages":[*prior, msg]}, cfg)
                    self.assertEqual(bool(out.get("__interrupt__")), case in ("different-thread","new-handle","legacy"))
                    if should_write:
                        self.assertIn("2/2", out["messages"][-1].content)
                        self.assertEqual(list(power.values()), [False,True,False])
                        app.invoke({"messages":[msg]},cfg)
                    if case == "separate-from-booking":
                        mentor.bind_tools.return_value.invoke.assert_called_once()
                        self.assertEqual(mentor.bind_tools.return_value.invoke.call_args.args[0][-1]["content"], raw)
                    else:
                        context.model_factory.get_chat_model.assert_not_called()
                    if case.startswith("noop-"):
                        self.assertEqual("无需写入" in out["messages"][-1].content, case == "noop-right")
                    self.assertEqual(packet.call_count, int(should_write))
                    if case not in ("different-thread","new-handle","legacy","rescoped"):
                        self.assertEqual(frames.count("residential.room.group_power_plan.v1"), 1)

    def test_native_mixed_lamp_group_is_one_reviewed_packet_or_no_write(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, MessagesState, StateGraph

        ns = self.route.__globals__
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"a" * 48)
        names = ["走廊灯1", "工位灯", "走廊灯2"]
        labels = ["灯1", "灯2", "灯3"]
        handles = {n: str(i+1)*64 for i, n in enumerate(names)}
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_batch_control=True,
                      room_named_lamp_control=True, web_score_key_file=str(key))
        policy["direct_group_power"] = {**{k: policy[k] for k in ("actor", "thread")},
                                        "lamps": dict(zip(labels, handles.values(), strict=True))}
        raw = "  走廊灯1开，走廊灯2关，其他都不动。 "
        goals = dict(zip(labels, ("on", "keep", "off"), strict=True))
        cases = ("both", "one", "noop", "offline", "unavailable", "revoked", "changed", "wrong-review",
                 "missing", "bogus", "uniform", "extra", "stale", "noop-wrong", "unsupported", "trace",
                 "retained-drift", "rebound", "lost-capability", "lost-ack")
        for case in cases:
            with self.subTest(case=case):
                self.binding.write_text(json.dumps(policy))
                power = dict(zip(names, [case.startswith("noop") or case == "one", True,
                                         not case.startswith("noop")], strict=True))
                original = power.copy()
                observations = []
                frames = []

                def room(*args, **kwargs):
                    observations.append(power.copy())
                    rows = [dict(label=l, display_name=n, product_type=3, online=True, state={"power": power[n]})
                            for l,n in zip(labels, names, strict=True)]
                    if case == "offline":
                        rows[1]["online"] = False
                    bindings = {n: {"bound": True, "target_handle": h} for n,h in handles.items()}
                    if case == "rebound" and len(observations) >= 2:
                        bindings[names[2]]["target_handle"] = "e"*64
                    capable = case != "unsupported" and not (case == "lost-capability" and len(observations) > 1)
                    return dict(devices=rows, observed_at=datetime.now(UTC).isoformat(), absolute_lamp_power=True,
                                group_lamp_power=True, group_lamp_member_goals=capable, lamp_bindings=bindings)

                def score(inputs, **opts):
                    system, user = inputs
                    self.assertEqual(user.content, raw)
                    kind, s = system.content.split("\n", 1)
                    frames.append(kind)
                    response = dict(mode="advice", executed=False, model="home-decision-9b", inference_ms=1,
                                    observed_at=json.loads(s)["observed_at"], goals=goals.copy())
                    if kind == "residential.room.group_power_plan.v1":
                        self.assertEqual(set(json.loads(s)), {"lamps", "observed_at"})
                        if case == "unavailable":
                            raise OSError("review")
                        if case == "revoked":
                            self.binding.write_text(json.dumps({**policy, "direct_group_power": None}))
                        if case in ("wrong-review", "noop-wrong"):
                            response["goals"][labels[2]] = "on"
                        if case == "stale":
                            response["observed_at"] = "old"
                        response.update(schema=kind, scope="immediate")
                    else:
                        response.update(target="group", action="set_member_power", group="全部走廊灯",
                                        members=labels[::2])
                        if case == "changed" and len(frames)>1:
                            response["goals"] = dict(zip(labels, ("off", "keep", "on"), strict=True))
                        if case == "missing":
                            del response["goals"][labels[1]]
                        if case == "bogus":
                            response["goals"][labels[2]] = False
                        if case == "extra":
                            response["goals"][labels[1]] = "on"
                        if case == "uniform":
                            response["goals"][labels[2]] = "on"
                        if case == "trace":
                            response["action"] = "turn_on"
                    return AIMessage(content=json.dumps(response))

                def dispatch(_policy, code, text, members, advice):
                    self.assertEqual((text, advice["action"]), (raw, "set_member_power"))
                    self.assertEqual([m["name"] for m in members], names[::2])
                    self.assertEqual([m["goal"] for m in members], [True, False])
                    if case == "lost-ack":
                        raise OSError("no receipt")
                    for m in members:
                        self.assertEqual(m["handle"], handles[m["name"]])
                        self.assertIs(m["before"], power[m["name"]])
                        power[m["name"]] = m["goal"]
                    if case == "retained-drift":
                        power[names[1]] = False
                    return [dict(message=m["message"], status="already_at_state" if m["before"] is m["goal"]
                                 else "power_observed") for m in members]

                model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
                model.invoke.side_effect = score
                packet = Mock(side_effect=dispatch)
                graph = StateGraph(MessagesState)
                graph.add_node("room", lambda state: {"messages": self.route(SimpleNamespace(model=model, state=state)).result})
                graph.add_edge(START, "room")
                graph.add_edge("room", END)
                app = graph.compile(checkpointer=InMemorySaver())
                cfg = {"configurable": {"thread_id": case}}
                msg = HumanMessage(content=raw, id="mixed-"+case)
                with patch.dict(ns, read_status=room, dispatch_lamp_group=packet,
                                web_lamp_score=Mock(side_effect=AssertionError("single fallback"))):
                    out = app.invoke({"messages": [msg]}, cfg)
                    self.assertFalse(out.get("__interrupt__"))
                    reply = out["messages"][-1]
                    if case in ("both", "one", "noop"):
                        self.assertEqual(list(power.values()), [True, True, False])
                        self.assertIn("无需写入" if case == "noop" else "2/2", reply.content)
                        self.assertEqual(frames.count("residential.room.group_power_plan.v1"), 1)
                    elif case == "retained-drift":
                        self.assertIn("清单外有 1 盏灯", reply.content)
                    else:
                        self.assertEqual(power, original)
                        self.assertNotIn("无需写入", reply.content)
                    if case in ("both", "one", "lost-ack", "retained-drift"):
                        app.invoke({"messages": [msg]}, cfg)
                        packet.assert_called_once()
                    else:
                        packet.assert_not_called()

    def test_native_group_card_binds_members_to_the_employee_and_claims_the_plan_once(self):
        from datetime import datetime, timezone
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, MessagesState, StateGraph
        from langgraph.types import Command
        from office_middleware_test import lamp_review

        ns = self.route.__globals__
        score_key = self.binding.with_suffix(".score-key")
        score_key.write_bytes(b"synthetic batch validation key" * 2)
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_batch_control=True,
                      room_named_lamp_control=True, web_score_key_file=str(score_key),
                      status=dict(host="127.0.0.1", port=12345, service_key="synthetic"))
        rows = [dict(label=f"灯{i}", display_name=f"灯带{i}", product_type=3, state={"power": False}, online=True)
                for i in (1, 2)]
        handles = {r["display_name"]: dict(bound=True, target_handle=str(i) * 64) for i,r in enumerate(rows)}
        rows[1]["demo_lamp"] = True
        handles["灯带2"].pop("target_handle")
        primary = self.binding.parent / "LocalDecisionModels" / "OfficeGateway" / "status.json"
        primary.parent.mkdir(parents=True)
        key_file = self.binding.parent / "status.key"
        key_file.write_bytes(b"synthetic")
        installed = dict(actor=policy["actor"], thread=policy["thread"], port=12345, status_key_file=str(key_file),
                         gateway_identity="test", room_id=8, node_id=3, product_type=3)
        room = dict(devices=rows, lamp_bindings=handles, observed_at=datetime.now(timezone.utc).isoformat())
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        model.invoke.return_value = AIMessage(content=json.dumps(dict(
            mode="advice", executed=False, model="home-decision-9b", inference_ms=1,
            observed_at=room["observed_at"], target="group", group="全部灯带", members=["灯1", "灯2"], action="turn_on")))
        raw = "麻烦点亮这屋的所有灯带"
        def device(_request, _policy, child, _history, _cmd, **kwargs):
            self.assertEqual(kwargs["employee_text"], raw)
            return ns["chat_reply"](json.dumps(dict(status="applied", message=child, gateway_ack=True, executed=True)))
        field = Mock(side_effect=device)
        def turn(state):
            response = self.route(SimpleNamespace(model=model, state=state))
            return {"messages": response.result}
        workflow = StateGraph(MessagesState)
        workflow.add_node("room", turn)
        workflow.add_edge(START, "room")
        workflow.add_edge("room", END)
        app = workflow.compile(checkpointer=InMemorySaver())
        with patch.dict(ns, read_status=Mock(return_value=room), request_lamp=field):
            for case, expected, sends in [("cancel", "已取消", 0), ("auto", "已取消", 0),
                                          ("rebound", "整批未发送", 0), ("offline", "整批未发送", 0),
                                          ("primary-rebound", "整批未发送", 0), ("revoked", "授权已变更", 0),
                                          ("expired", "过期", 0),
                                          ("confirm", "批量操作回执", 2)]:
                with self.subTest(case=case):
                    handles["灯带1"]["target_handle"] = "0" * 64
                    rows[1]["online"] = True
                    self.binding.write_text(json.dumps(policy))
                    primary.write_text(json.dumps(installed))
                    cfg = {"configurable": {"thread_id": case}}
                    msg = HumanMessage(content=raw, id=case)
                    count = field.call_count
                    pending = app.invoke({"messages": [msg]}, cfg)
                    question = pending["__interrupt__"][0].value["action_requests"][0]["args"]["questions"][0]
                    self.assertIn("开灯 · 2 项：灯带1、灯带2", question["question"])
                    self.assertEqual(model.invoke.call_args.args[0][-1].content, raw)
                    self.assertEqual(field.call_count, count)
                    scores = model.invoke.call_count
                    if case == "rebound":
                        handles["灯带1"]["target_handle"] = "c" * 64
                    elif case == "primary-rebound":
                        primary.write_text(json.dumps({**installed, "node_id": 4}))
                    elif case == "offline":
                        rows[1]["online"] = False
                    elif case == "revoked":
                        self.binding.write_text(json.dumps({**policy, "room_batch_control": False}))
                    elif case == "expired":
                        import sqlite3
                        from contextlib import closing
                        with closing(sqlite3.connect(lamp_review._database())) as db, db:
                            db.execute("UPDATE reviews SET created=0 WHERE message=?", (case,))
                    decision = {"type": "respond", "message": "本次批量操作: 确认开灯 · 2 项"}
                    if case == "auto":
                        decision = {"type": "approve"}
                    elif case == "cancel":
                        decision = {"type": "respond", "message": "本次批量操作: 取消"}
                    outcome = app.invoke(Command(resume={"decisions": [decision]}), cfg)
                    self.assertIn(expected, outcome["messages"][-1].content)
                    self.assertEqual(model.invoke.call_count, scores + (1 if sends else 0))
                    self.assertEqual(field.call_count, count + sends)
                    self.route(SimpleNamespace(model=model, state={"messages": [msg]}))
                    self.assertEqual(field.call_count, count + sends)

    def test_next_lamp_is_scored_during_readback_and_posted_only_after_a_verified_receipt(self):
        from contextlib import closing
        from datetime import datetime, timezone
        from unittest.mock import Mock

        ns = self.route.__globals__
        batch = importlib.import_module("office_middleware_test.room_batch")
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(self.binding.parent)}))
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic-key-for-group-read-ahead" * 2)
        names = ["灯带1", "灯带2"]
        raw = "帮我把所有灯带打开"
        targets = [dict(label=n, name=n) for n in names]
        snapshot = dict(observed_at=datetime.now(timezone.utc).isoformat(),
                        devices=[dict(label=n, display_name=n, product_type=3, online=True,
                                      state={"power": False}) for n in names],
                        lamp_bindings={n: dict(bound=True, target_handle=str(i) * 64) for i, n in enumerate(names)})
        policy = dict(actor="u", thread="t", web_score_key_file=str(key), room_named_lamp_control=True,
                      host="127.0.0.1", service_key="fixture")
        decision = dict(action="turn_on", group="全部灯带", members=names)
        for case in ("complete", "missing_ack", "model_failure", "stale"):
            with self.subTest(case=case), closing(batch.database()) as db:
                first_post = threading.Event()
                second_score = threading.Event()
                scores, posts = [], []
                order_errors = []
                def score(_request, frame, utterance):
                    self.assertEqual(utterance, raw)
                    name = json.loads(frame.split("\n", 1)[1])["lamp_name"]
                    scores.append(name)
                    if name == names[1]:
                        self.assertTrue(first_post.wait(3))
                        second_score.set()
                        if case == "model_failure":
                            raise RuntimeError("synthetic provider failure")
                    return SimpleNamespace(text=json.dumps(dict(mode="advice", model="home-decision-9b",
                        lamp_name=name, power_before=False, model_action="turn_on", executed=False, inference_ms=2)))

                def read(_policy, *, room=False, named_lamp=None):
                    if room:
                        rows = [{**r, "state": {"power": r["display_name"] in posts}}
                                for r in snapshot["devices"]]
                        return dict(snapshot, devices=rows, observed_at=datetime.now(timezone.utc).isoformat())
                    return dict(snapshot["lamp_bindings"][named_lamp], name=named_lamp, online=True, power=False)

                class Field(BaseHTTPRequestHandler):
                    def log_message(self, *_):
                        pass

                    def do_POST(self):
                        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                        name = body["advice"]["lamp_name"]
                        posts.append(name)
                        if name == names[0]:
                            first_post.set()
                            if not second_score.wait(3):
                                order_errors.append("second lamp was not scored during the first readback")
                        else:
                            with closing(batch.database()) as field_db:
                                previous = field_db.execute(
                                    "SELECT i.data FROM batch_items i JOIN batches b ON b.code=i.code "
                                    "WHERE b.actor=? AND b.thread=? AND b.source=? AND i.seq=0",
                                    (policy["actor"], policy["thread"], case),
                                ).fetchone()
                                if json.loads(previous[0]).get("gateway_ack") is not True:
                                    order_errors.append("second write preceded the first verified receipt")
                        ack = case != "missing_ack"
                        result = dict(environment="fixture", message=body["message"], lamp_name=name,
                                      target_handle=body["target_handle"], power_after=True, gateway_ack=ack,
                                      executed=ack, status="applied", restore_ref=body["message"])
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(json.dumps(result).encode())

                plan = {**decision, "text": raw, "members": targets,
                        "lamp_handles": {n: snapshot["lamp_bindings"][n]["target_handle"] for n in names}}
                # A stale room snapshot after the first receipt must discard its prefetched score.
                fresh = Mock(side_effect=[True, True, False, True]) if case == "stale" else Mock(return_value=True)
                with HTTPServer(("127.0.0.1", 0), Field) as server:
                    policy["port"] = server.server_port
                    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                    worker.start()
                    try:
                        with patch.dict(ns, read_status=read, registered_model=lambda *_: True, score_advice=score,
                                        room_sample_current=fresh):
                            ns["execute_room_batch"](object(), policy, case, [], reviewed_plan=plan)
                    finally:
                        server.shutdown()
                        worker.join()
                self.assertEqual(order_errors, [])
                self.assertEqual(scores, names + ([names[1]] if case == "stale" else []))
                success = case in ("complete", "stale")
                self.assertEqual(posts, names if success else names[:1])
                code, state = db.execute("SELECT code,state FROM batches WHERE source=?", (case,)).fetchone()
                self.assertEqual(state, "complete" if success else "requires_review")
                if case == "model_failure":
                    saved = db.execute("SELECT data FROM batch_items WHERE code=? AND seq=0", (code,)).fetchone()
                    self.assertIs(json.loads(saved[0])["gateway_ack"], True)

    def test_group_contact_scores_overlap_readback_but_writes_require_the_prior_receipt(self):
        from contextlib import closing
        from datetime import UTC, datetime
        from office_middleware_test import room_batch as batch
        from office_middleware_test.lamp_score_receipt import policy_context, verify_channel

        ns = self.route.__globals__
        raw = "  那两路触点都请断开。  "
        label = "双路继电器1"
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"synthetic-batch-channel-key" * 2)
        digest = "a" * 64
        policy = dict(actor="test-user", thread="test-thread", host="127.0.0.1", service_key="fixture",
                      channel_control=True, channel_web_score_key_file=str(key), channel_policy_sha256=digest,
                      room_batch_contacts=[[label, 1], [label, 2]])
        snapshot = dict(observed_at=datetime.now(UTC).isoformat(), devices=[
            dict(product_type=7, label=label, online=True, state={"channel_power": {"1": True, "2": True}})])
        plan = dict(action="open_contact", group="全部双路继电器", text=raw,
                    members=[dict(label=label, channel=str(i)) for i in (1, 2)])
        for case in ("complete", "no_ack", "sibling_changed", "wrong_model_channel", "model_failure", "stale"):
            with self.subTest(case=case), closing(batch.database()) as db:
                posts, scores, reads, errors = [], [], [], []
                pending_readback = threading.Event()
                second_score = threading.Event()
                expired = threading.Event()

                def read(_policy, **options):
                    if options.get("room"):
                        channels = {str(i): i not in posts for i in (1, 2)}
                        row = dict(snapshot["devices"][0], state={"channel_power": channels})
                        return dict(snapshot, devices=[row], observed_at=datetime.now(UTC).isoformat())
                    reads.append(options["channel"])
                    return False

                def score(_request, frame, text):
                    schema, body = frame.split("\n", 1)
                    state = json.loads(body)
                    number = state["channel"]
                    self.assertEqual((text, schema), (raw, "residential.channel.observation.v1"))
                    self.assertNotIn("goal_closed", state)
                    scores.append((number, state["contact_closed"]))
                    if number == 2:
                        self.assertTrue(pending_readback.wait(3))
                        second_score.set()
                        if case == "model_failure":
                            raise RuntimeError("synthetic model unavailable")
                        if case == "wrong_model_channel":
                            state["channel"] = 1
                    action = "open_contact" if state["contact_closed"] else "keep"
                    return SimpleNamespace(text=json.dumps(dict(**state, mode="advice", model="home-decision-9b",
                        model_action=action, executed=False, inference_ms=2)))

                class Field(BaseHTTPRequestHandler):
                    def log_message(self, *_):
                        pass

                    def do_POST(self):
                        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                        ctx = policy_context(policy["actor"], policy["thread"], body["message"], raw, digest)
                        advice = verify_channel(key, body["advice"], ctx)
                        number = advice["channel"]
                        posts.append(number)
                        if self.path != "/channel-turn" or body["text"] != raw or advice["goal_closed"] is not False:
                            errors.append("wrong field request")
                        if number == 1:
                            pending_readback.set()
                            if not second_score.wait(3):
                                errors.append("next score did not start during readback")
                            if case == "stale":
                                expired.set()
                        else:
                            with closing(batch.database()) as field_db:
                                row = field_db.execute("SELECT i.data FROM batch_items i JOIN batches b ON i.code=b.code "
                                    "WHERE b.source=? AND i.seq=0", (case,)).fetchone()
                            if not row or json.loads(row[0]).get("gateway_ack") is not True:
                                errors.append("second write preceded the recorded first receipt")
                        changed = advice["contact_closed"]
                        ack = case != "no_ack"
                        receipt = dict(environment="fixture", message=body["message"], label=label, channel=number,
                            requested_closed=False, contact_before=changed, contact_after=False,
                            model_action=advice["model_action"], status="contact_observed" if changed else "already_at_state",
                            gateway_ack=ack, other_contacts_unchanged=(case != "sibling_changed"),
                            executed=(True if ack else None) if changed else False)
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(json.dumps(receipt).encode())

                with HTTPServer(("127.0.0.1", 0), Field) as server:
                    policy["port"] = server.server_port
                    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                    worker.start()
                    try:
                        with patch.dict(ns, read_status=read, score_advice=score, registered_model=lambda *_: True,
                                        room_sample_current=lambda _: not expired.is_set() or len(posts) == 2):
                            ns["execute_room_batch"](object(), policy, case, [], reviewed_plan=plan)
                            ns["execute_room_batch"](object(), policy, case, [], reviewed_plan=plan)
                    finally:
                        server.shutdown()
                        worker.join()
                success = case in ("complete", "stale")
                self.assertEqual(errors, [])
                self.assertEqual(posts, [1, 2] if success else [1])
                self.assertEqual(scores, [(1, True), (2, True)] + ([(2, False)] if case == "stale" else []))
                self.assertEqual(reads, [(label, "2")] if case == "stale" else [])
                state, = db.execute("SELECT state FROM batches WHERE source=?", (case,)).fetchone()
                self.assertEqual(state, "complete" if success else "requires_review")

    def test_room_curtain_without_employee_signer_uses_original_words_and_expected_goal(self):
        from datetime import datetime, timezone
        from unittest.mock import Mock

        mod = self.route.__globals__
        policy = dict(curtain_control=True, curtain_positions=[0, 50, 100],
                      curtain_policy_sha256="1" * 64)
        row = dict(product_type=6, label="窗帘1", online=True, state=dict(
            position_percent=50, target_position_percent=50, travel_calibrated=True))
        room = dict(observed_at=datetime.now(timezone.utc).isoformat(), devices=[row])
        raw = "  百分之一百，帘子就开到这儿  "
        decision = dict(curtain_position=dict(before=50, goal=100))
        post = Mock(return_value="field receipt")
        with patch.dict(mod, request_curtain_position=post):
            self.assertEqual(mod["execute_room_curtain"](policy, "msg", raw, room, row, decision), "field receipt")
            post.assert_called_once_with(policy, "msg", raw, 100, raw_request=True)
            post.reset_mock()
            bad_policy = {**policy, "curtain_web_score_key_file": ""}
            mod["execute_room_curtain"](bad_policy, "msg2", raw, room, row, decision)
            post.assert_not_called()

    def test_model_selected_open_curtain_shows_enrolled_positions(self):
        from datetime import datetime, timezone
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage

        mod = self.route.__globals__
        read = dict(observed_at=datetime.now(timezone.utc).isoformat(), devices=[dict(
            product_type=6, label="窗帘1", online=True, state={"position_percent": 0})])
        policy = dict(curtain_control=True, curtain_positions=[0, 5])
        request = Mock()
        actual = dict(mode="advice", model="home-decision-9b", inference_ms=1, executed=False,
                      target="窗帘1", action="open", observed_at=read["observed_at"])
        reply = AIMessage(content=json.dumps(actual))
        with patch.dict(mod, {"registered_model": lambda *_: True, "read_status": Mock(return_value=read),
                              "score_advice": Mock(return_value=reply), "move_curtain": Mock()}):
            result = mod["route_room"](request, policy, "把窗帘打开", "test-curtain", [])
            self.assertIn("0%、5%", result.result[0].content)
            self.assertIn("把办公室窗帘调到5%", result.result[0].content)
            mod["move_curtain"].assert_not_called()

    def test_employee_can_review_the_model_selected_lamp_without_retyping_a_command(self):
        import asyncio
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, MessagesState, StateGraph
        from langgraph.types import Command
        from office_middleware_test import lamp_review

        ns = self.route.__globals__
        lamp = dict(label="色温灯2", display_name="筒灯", product_type=3, online=True,
                    demo_lamp=True, state={"power": False})
        snapshot = dict(observed_at="2026-01-01T00:00:00+00:00", devices=[lamp])
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_lamp_control=True,
                      web_score_key_file="fixture")
        self.binding.write_text(json.dumps(policy))
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        model.invoke.return_value = AIMessage(content=json.dumps(dict(
            mode="advice", model="home-decision-9b", observed_at=snapshot["observed_at"], target=lamp["label"],
            action="turn_on", executed=False, inference_ms=3)))
        dispatch = Mock(return_value=ns["chat_reply"]("field receipt"))

        async def run_scenarios():
            async def turn(state):
                response = await ns["LampTurn"]().awrap_model_call(SimpleNamespace(model=model, state=state), None)
                return {"messages": response.result}

            graph = StateGraph(MessagesState)
            graph.add_node("employee", turn)
            graph.add_edge(START, "employee")
            graph.add_edge("employee", END)
            app = graph.compile(checkpointer=InMemorySaver())
            for case, wording, expected in [
                ("approve", "麻烦把办公室的筒灯打开一下。", "field receipt"),
                ("reject", "怎么打开办公室筒灯？", "已取消"),
                ("allow-all", "请点亮办公室筒灯。", "已取消"),
                ("rebound", "把筒灯点亮。", "未找到原来展示"),
                ("changed", "帮我点亮筒灯。", "灯态"),
                ("revoked", "筒灯打开一下。", "现场授权"),
                ("expired", "打开这盏筒灯吧。", "过期"),
            ]:
                cfg = {"configurable": {"thread_id": case}}
                message = HumanMessage(content=wording, id=case)
                calls = dispatch.call_count
                pending = await app.ainvoke({"messages": [message]}, cfg)
                action, = pending["__interrupt__"][0].value["action_requests"]
                self.assertEqual(action["name"], "ask_user_question")
                self.assertEqual(action["args"]["questions"][0]["options"][0]["label"], "只打开「筒灯」")
                self.assertEqual(model.invoke.call_args.args[0][-1].content, wording)
                model_count = model.invoke.call_count
                self.assertEqual(dispatch.call_count, calls)
                if case == "rebound":
                    lamp["display_name"] = "其他"
                if case == "changed":
                    lamp["state"]["power"] = True
                if case == "revoked":
                    self.binding.write_text(json.dumps({**policy, "room_lamp_control": False}))
                if case == "expired":
                    import sqlite3
                    from contextlib import closing
                    with closing(sqlite3.connect(lamp_review._database())) as db, db:
                        db.execute("UPDATE reviews SET created=0 WHERE message=?", (case,))
                answer = {"type": "respond", "message": "本次单灯操作: 只打开「筒灯」"}
                if case in ("reject", "allow-all"):
                    answer = {"type": "reject" if case == "reject" else "approve"}
                result = await app.ainvoke(Command(resume={"decisions": [answer]}), cfg)
                self.assertIn(expected, result["messages"][-1].content)
                self.assertEqual(model.invoke.call_count, model_count)
                if case == "approve":
                    self.assertEqual(dispatch.call_args.args[4], "打开办公室演示灯")
                    self.assertEqual(dispatch.call_args.kwargs["employee_text"], wording)
                    self.assertEqual(dispatch.call_count, calls + 1)
                    repeated = self.route(SimpleNamespace(model=model, state={"messages": [message]}))
                    self.assertIn("已处理", repeated.result[0].content)
                    self.assertEqual(dispatch.call_count, calls + 1)
                else:
                    self.assertEqual(dispatch.call_count, calls)
                lamp.update(display_name="筒灯", state={"power": False})
                self.binding.write_text(json.dumps(policy))

        with patch.dict(ns, read_status=Mock(return_value=snapshot), request_lamp=dispatch):
            asyncio.run(run_scenarios())

    def test_named_review_pins_binding_and_restore_receipt(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage
        from office_middleware_test import lamp_review

        ns = self.route.__globals__
        handle = "a" * 64
        row = dict(label="色温灯4", display_name="射灯", product_type=3, online=True, state={"power": False})
        snapshot = {"devices": [row]}
        observed = dict(name="射灯", target_handle=handle, bound=True, online=True, power=False)
        def read(_policy, *, room=False, named_lamp=None):
            return snapshot if room else observed
        policy = dict(actor="u", thread="t", room_named_lamp_control=True, web_score_key_file="fixture")
        dispatch = Mock(return_value=ns["chat_reply"]("accepted"))
        self.enterContext(patch.dict(ns, read_status=read, request_lamp=dispatch, registered_model=lambda *_: True))
        self.enterContext(patch.object(lamp_review, "interactive", return_value=True))
        prompt = self.enterContext(patch.object(lamp_review, "interrupt"))
        for case in ("open", "close", "replaced", "lost-opening"):
            opening = case == "open"
            row["state"]["power"] = observed["power"] = not opening
            observed["target_handle"] = ("b" * 64) if case == "replaced" else handle
            text = "麻烦把射灯点亮。" if opening else "把射灯熄灭一下。"
            cmd = ("打开办公室" if opening else "关闭办公室") + "射灯"
            history = [AIMessage(content="", additional_kwargs={"office_lamp_restore_ref":"earlier",
                                                                 "office_lamp_target":handle})]
            offer = dict(label=row["label"], name=row["display_name"], command=cmd, handle=handle,
                         restore_ref=None if opening else "earlier", action="turn_on" if opening else "turn_off",
                         raw_digest=lamp_review.raw_digest(text))
            verb = "打开" if opening else "关闭"
            prompt.return_value = {"decisions": [{"type": "respond", "message": f"本次单灯操作: 只{verb}「射灯」"}]}
            saved = lamp_review.lookup(policy, case, offer=offer)
            self.assertIsNone(lamp_review.lookup({**policy,"thread":"someone-else"}, case))
            if case == "lost-opening":
                history = []
            calls = dispatch.call_count
            ns["finish_review"](None, policy, case, text, history, saved)
            if case in ("open", "close"):
                self.assertEqual(dispatch.call_args.args[4], cmd)
                self.assertEqual(dispatch.call_args.kwargs["employee_text"], text)
                self.assertEqual(dispatch.call_args.kwargs["room_named"]["target_handle"], handle)
                self.assertEqual(dispatch.call_args.kwargs["restore_reference"], offer["restore_ref"])
                self.assertEqual(dispatch.call_count, calls+1)
            else:
                self.assertEqual(dispatch.call_count, calls)

    def test_room_never_applies_a_color_direction_without_a_target_temperature(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        scene = dict(id="end", name="离场", description="收工", steps=[], revision="a" * 64)
        lamp = dict(label="A", product_type=3, display_name="阅读灯", online=True,
                    state=dict(power=True, brightness_percent=40, color_temperature_kelvin=4000))
        snapshot = dict(devices=[lamp], observed_at=datetime.now(UTC).isoformat())
        for scenes in (False, True):
            for receipts in (False, True):
                policy = dict(actor="test-user", thread="test-thread", room_advice=True, channel_control=True,
                              room_batch_control=True, property_control=True, property_web_score_key_file="fixture",
                              room_property_receipts=receipts, lamp_kelvin_choices={"A": "device_range"},
                              registered_scenes=[scene] if scenes else [])
                self.binding.write_text(json.dumps(policy))
                for action, raw in (("cooler", "阅读灯冷一些"), ("warmer", "  阅读灯调暖些。  ")):
                    with self.subTest(scenes=scenes, receipts=receipts, action=action):
                        message = HumanMessage(content=raw, id=f"{action}-{scenes}-{receipts}")
                        request = SimpleNamespace(state={"messages": [message]})
                        result = dict(mode="advice", model="home-decision-9b", observed_at=snapshot["observed_at"],
                                      target="A", action=action, inference_ms=30, executed=False)
                        score = Mock(return_value=AIMessage(content=json.dumps(result)))
                        blocked = Mock(side_effect=AssertionError("unexpected fallback or command"))
                        with patch.dict(self.route.__globals__, registered_model=lambda *_: True, score_advice=score,
                                        read_status=Mock(return_value=snapshot), scoped_advice=blocked,
                                        scoped_contact_turn=blocked, request_lamp=blocked, request_property=blocked,
                                        room_power_turn=blocked, request_channel_change=blocked):
                            reply = self.route(request).result[0]
                        score.assert_called_once()
                        self.assertEqual(score.call_args.args[-1], raw)
                        schema, frame = score.call_args.args[-2].split("\n", 1)
                        if scenes:
                            self.assertEqual(schema, "residential.room.with_scenes.v1")
                            self.assertEqual(json.loads(frame)["room_schema"], "lamp_goals")
                        else:
                            self.assertEqual(schema, "residential.room.observation.v6")
                        self.assertIn("本次未改变设备", reply.content)
                        blocked.assert_not_called()

    def test_inconclusive_lamp_scope_does_not_offer_recovery_retry_or_write(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        self.binding.write_text(json.dumps(dict(actor="test-user", thread="test-thread", room_advice=True,
                                                channel_control=True, room_batch_control=True)))
        lamps = [dict(label=name, display_name=name, product_type=3, online=True, state=dict(power=False))
                 for name in ("台灯", "壁灯", "主灯")]
        snapshot = dict(devices=lamps, observed_at=datetime.now(UTC).isoformat())
        raw = "只开台灯就行，壁灯保持原样"
        message = HumanMessage(content=raw, id="scope-disagreement")
        request = SimpleNamespace(state={"messages": [message]})
        result = dict(mode="advice", model="home-decision-9b", observed_at=snapshot["observed_at"],
                      target=None, action="clarify", inference_ms=30, executed=False, request_purpose="operate")
        score = Mock(return_value=AIMessage(content=json.dumps(result)))
        read = Mock(return_value=snapshot)
        blocked = Mock(side_effect=AssertionError("unexpected fallback or command"))
        with patch.dict(self.route.__globals__, registered_model=lambda *_: True, score_advice=score,
                        read_status=read, scoped_advice=blocked, scoped_contact_turn=blocked,
                        request_lamp=blocked, room_power_turn=blocked, request_channel_change=blocked,
                        dispatch_lamp_group=blocked, finish_review=blocked):
            reply = self.route(request).result[0]
        read.assert_called_once()
        score.assert_called_once()
        self.assertEqual(score.call_args.args[-1], raw)
        self.assertIn("本次没有操作设备", reply.content)
        self.assertNotIn("恢复", reply.content)
        blocked.assert_not_called()

    def test_room_clarifies_the_model_selected_task_without_retrying_a_single_part(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        self.binding.write_text(json.dumps(dict(actor="test-user", thread="test-thread", room_advice=True,
                                                channel_control=True, room_batch_control=True)))
        snapshot = {"devices": [], "observed_at": datetime.now(UTC).isoformat()}
        raw = "  合成示例，保留原话和标点。 "
        for purpose, phrase in [("read", "查询"), ("operate", "设备和动作"), ("mixed", "分开发送")]:
            with self.subTest(purpose=purpose):
                request = SimpleNamespace(state={"messages": [HumanMessage(content=raw, id=purpose)]})
                result = dict(mode="advice", model="home-decision-9b", observed_at=snapshot["observed_at"],
                              target=None, action="clarify", inference_ms=32, executed=False, request_purpose=purpose)
                score = Mock(return_value=AIMessage(content=json.dumps(result)))
                blocked = Mock(side_effect=AssertionError("unexpected retry or device command"))
                with patch.dict(self.route.__globals__, registered_model=lambda *_: True, score_advice=score,
                                read_status=Mock(return_value=snapshot), scoped_advice=blocked,
                                scoped_contact_turn=blocked, request_lamp=blocked, request_channel_change=blocked):
                    reply = self.route(request).result[0]
                score.assert_called_once()
                self.assertEqual(score.call_args.args[-1], raw)
                self.assertIn(phrase, reply.content)
                self.assertNotIn("恢复设备", reply.content)
                blocked.assert_not_called()

    def test_room_recheck_holds_a_changed_lamp_and_recovery_requires_the_open_turn(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        g = self.route.__globals__
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, room_lamp_control=True,
                      web_score_key_file="fixture", service_key="fixture", host="127.0.0.1", port=1)
        self.binding.write_text(json.dumps(policy))
        with patch.object(g["http"].client, "HTTPConnection") as http:
            for power, decision in [(True, "keep"), (False, "clarify")]:
                with patch.dict(g, {"web_lamp_score": Mock(return_value={"power_before": power, "model_action": decision})}):
                    out = g["request_lamp"](None, policy, "open", [], "打开办公室演示灯", recheck_open=True)
                self.assertIn("复读", out.result[0].content)
                http.return_value.connect.assert_not_called()
        restore = HumanMessage(content="恢复办公室演示灯", id="restore")
        request = SimpleNamespace(state={"messages": [restore]})
        dispatch = Mock()
        snapshot = {"devices": [], "observed_at": "2026-12-10T00:00:00+00:00"}
        score = Mock(return_value=AIMessage(content=json.dumps(dict(mode="advice", model="home-decision-9b",
            target=None, action="clarify", inference_ms=1, executed=False, observed_at=snapshot["observed_at"]))))
        with patch.dict(g, registered_model=lambda *_: True, read_status=Mock(return_value=snapshot),
                        score_advice=score, request_lamp=dispatch):
            for case, older in enumerate(([], [AIMessage(content="模拟回执", additional_kwargs={"office_lamp_restore_ref": "open"})])):
                restore = HumanMessage(content="恢复办公室演示灯", id=f"restore-{case}")
                request.state["messages"] = [*older, restore]
                self.assertIn("已完成回执", self.route(request).result[0].content)
                frame, raw = score.call_args.args[1:]
                self.assertTrue(frame.startswith("residential.room.observation.v4\n"))
                self.assertEqual(json.loads(frame.split("\n", 1)[1])["completed_power_changes"], [])
                self.assertEqual(raw, restore.content)
                self.assertIn("已处理", self.route(request).result[0].content)
            self.assertEqual(score.call_count, 2)
            dispatch.assert_not_called()

    def test_employee_room_dispatches_only_matching_enrolled_device_actions(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        root = Path(__file__).resolve().parents[1] / "plugins/office-lamp"
        spec = importlib.util.spec_from_file_location("office_room_test", root / "main.py",
                                                      submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: module}))
        spec.loader.exec_module(module)
        self.enterContext(patch.object(module, "runtime_config", self.route.__globals__["runtime_config"]))
        devices = [
            dict(label="灯1", display_name="台灯", product_type=3, online=True, state={"power": False}),
            dict(label="窗帘1", product_type=6, online=True, state={"position_percent": 10}),
            dict(label="开关面板3", product_type=13, online=True, state={"channel_power": {"2": False}}),
            dict(label="双路继电器1", product_type=7, online=True, state={"channel_power": {"1": True}}),
        ]
        snapshot = dict(observed_at="2026-01-01T00:00:00+00:00", devices=devices)
        observation = dict(online=True, calibrated=True, target=10, position=10)
        self.enterContext(patch.object(module, "read_status", side_effect=lambda *args, **kw:
                                      observation if kw.get("curtain_observation") else snapshot))
        lamp = self.enterContext(patch.object(module, "request_lamp", return_value=module.chat_reply("lamp")))
        curtain = self.enterContext(patch.object(module, "request_curtain_position", return_value=module.chat_reply("curtain")))
        channel = self.enterContext(patch.object(module, "request_channel_change", return_value="channel"))
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, web_score_key_file="fixture")
        cases = [
            ("打开办公室台灯", "灯1", "turn_on", "room_named_lamp_control", lamp),
            ("把办公室窗帘调到35%", "窗帘1", "position", "curtain_control", curtain),
            ("闭合办公室开关面板3第2路触点", "开关面板3", "close_contact", "channel_control", channel),
            ("断开办公室双路继电器1第1路触点", "双路继电器1", "open_contact", "channel_control", channel),
        ]
        for text, target, action, flag, handler in cases:
            for utterance, selected, enabled, accepted in (
                (text, target, True, True), (text, target, False, False),
                ("明天" + text, target, True, False),
                (text, "灯1" if target != "灯1" else "开关面板3", True, False),
            ):
                with self.subTest(utterance=utterance, selected=selected, enabled=enabled):
                    for dispatch in (lamp, curtain, channel):
                        dispatch.reset_mock()
                    self.binding.write_text(json.dumps({**policy, flag: enabled}))
                    extra = {}
                    if flag == "channel_control":
                        from datetime import UTC, datetime
                        snapshot["observed_at"] = datetime.now(UTC).isoformat()
                        if utterance == text:
                            number = 2 if action == "close_contact" else 1
                            extra["room_contact"] = {"channel": number, "before": number == 1, "goal": number == 2}
                    room_reply = AIMessage(content=json.dumps(dict(
                        model="home-decision-9b", mode="advice", observed_at=snapshot["observed_at"],
                        target=selected, action=action, inference_ms=3, executed=False, **extra)))
                    def scored(messages, **kwargs):
                        if not messages[0].content.startswith("residential.curtain.observation.v1\n"):
                            return room_reply
                        self.assertEqual(messages[-1].content, utterance)
                        immediate = utterance == text
                        return AIMessage(content=json.dumps(dict(mode="advice", model="home-decision-9b",
                            executed=False, inference_ms=3, position_before=10,
                            model_action="set_position" if immediate else "clarify",
                            proposed_position=35 if immediate else None)))
                    model.invoke.side_effect = scored
                    req = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=utterance, id=secrets.token_hex(12))]})
                    result = module.route(req)
                    self.assertEqual(model.invoke.call_args.args[0][-1].content, utterance)
                    self.assertEqual(handler.called, accepted)
                    self.assertEqual(sum(h.call_count for h in (lamp, curtain, channel)), int(accepted))
                    if not accepted and target == "窗帘1" and utterance != text:
                        self.assertIn("未选择", result.result[0].content)
                    elif not accepted and flag == "channel_control":
                        self.assertTrue(any(term in result.result[0].content for term in ("未", "没有", "不符", "不一致", "不匹配")))
                    elif not accepted:
                        self.assertIn("预览", result.result[0].content)

        settings = {**policy, "room_named_lamp_control": True}
        target = devices[0]
        for power, bound, extra, expected in [
            (False, True, [], "打开办公室台灯"),
            (False, False, [], None),
            (True, True, [], None),
            (False, True, [{**target, "label": "灯2"}], None),
        ]:
            with self.subTest(power=power, bound=bound, duplicate=bool(extra)), patch.object(
                module, "read_status", return_value={"name": "台灯", "bound": bound, "power": power}
            ):
                self.assertEqual(module.lamp_preview_command(settings, target, devices + extra, "turn_on", []),
                                 expected)

    def test_reloaded_scored_and_legacy_readbacks_keep_the_open_turn_for_restore(self):
        from langchain_core.messages import AIMessage, HumanMessage

        find_ref = self.route.__globals__["last_restore_ref"]
        receipt = dict(status="applied", executed=True, power_after=True, restore_ref="opened", environment="office")
        label = "办公室演示灯 · 网关已读回开启"
        prefix = "本次网关读数为关。DGX 动作 turn_on，推理 233 毫秒。"
        current = "操作前网关读数为关。DGX 建议 turn_on，推理 233 毫秒。"
        for header in (label, prefix + label, prefix + label + "，开灯指令已有网关确认",
                       current + label, current + label + "，开灯指令已有网关确认"):
            text = header + "\n\n" + json.dumps(receipt)
            self.assertEqual(find_ref([AIMessage(content=text)]), "opened")
            self.assertIsNone(find_ref([HumanMessage(content=text)]))
        for version in (prefix, current):
            for invalid in (version.replace("为关", "为开"), version.replace("turn_on", "turn_off")):
                text = invalid + label + "\n\n" + json.dumps(receipt)
                self.assertIsNone(find_ref([AIMessage(content=text)]))
        text = prefix + label + "，开灯指令未获网关确认\n\n" + json.dumps(
            {**receipt, "gateway_ack": False, "executed": None}
        )
        self.assertEqual(find_ref([AIMessage(content=text)]), "opened")
        for change in (dict(status="restored"), dict(executed=False), dict(power_after=False), dict(environment="fixture")):
            text = prefix + label + "\n\n" + json.dumps({**receipt, **change})
            self.assertIsNone(find_ref([AIMessage(content=text)]))

    def test_restore_uses_the_requested_lamp_in_reloaded_and_live_history(self):
        from langchain_core.messages import AIMessage

        find_ref = self.route.__globals__["last_restore_ref"]
        key_a, key_b = "1" * 64, "2" * 64
        receipt = dict(status="applied", executed=True, power_after=True, restore_ref="opened-a",
                       environment="office", lamp_name="书房灯", target_handle=key_a)
        history = [
            AIMessage(content="办公室演示灯 · 网关已读回开启", additional_kwargs={"office_lamp_restore_ref": "primary"}),
            AIMessage(content="书房灯 · 网关已读回开启\n\n" + json.dumps(receipt)),
            AIMessage(content="台灯 · 网关已读回开启", additional_kwargs={
                "office_lamp_restore_ref": "opened-b", "office_lamp_target": key_b,
            }),
        ]
        self.assertEqual(find_ref(history), "primary")
        self.assertEqual(find_ref(history, key_a), "opened-a")
        self.assertEqual(find_ref(history, key_b), "opened-b")
        self.assertIsNone(find_ref(history, "3" * 64))


    def test_restore_clears_only_its_matching_opening_across_reloads(self):
        from langchain_core.messages import AIMessage

        find = self.route.__globals__["last_restore_ref"]
        key_a, key_b = "a" * 64, "b" * 64

        def opened(ref, key):
            return AIMessage(content="现场回执", additional_kwargs={
                "office_lamp_restore_ref": ref, "office_lamp_target": key,
            })

        def restored(key, ref=None):
            payload = {"environment": "office", "status": "restored", "power_after": False,
                       "executed": True, "gateway_ack": True, "lamp_name": "书房灯", "target_handle": key}
            if ref is not None:
                payload["restore_for"] = ref
            return AIMessage(content="书房灯 · 网关已读回原来的关闭状态，恢复指令已有网关确认\n\n" + json.dumps(payload))

        history = [opened("a-1", key_a), opened("b-1", key_b)]
        for end in (restored(key_a, "a-1"), restored(key_a), AIMessage(content="回执", additional_kwargs={
            "office_lamp_restored_ref": "a-1", "office_lamp_target": key_a,
        })):
            self.assertIsNone(find([*history, end], key_a))
            self.assertEqual(find([*history, end], key_b), "b-1")
        reopened = [*history, restored(key_a, "a-1"), opened("a-2", key_a)]
        self.assertEqual(find([*reopened, restored(key_a, "a-1")], key_a), "a-2")
        self.assertIsNone(find([*reopened, restored(key_a, "a-2")], key_a))

    def test_closed_single_lamp_does_not_reuse_older_batch_receipt(self):
        from langchain_core.messages import AIMessage

        named = self.route.__globals__["named_restore_ref"]
        key = "a" * 64
        history = [AIMessage(content="现场恢复回执", additional_kwargs={
            "office_lamp_restored_ref": "child-1", "office_lamp_target": key,
        })]
        batch = SimpleNamespace(latest_item=lambda *args: {"status": "applied", "restore_ref": "child-1"})
        self.assertIsNone(named(history, None, batch, {}, "台灯", key))

    def test_https_provider_must_match_the_enrollment_receipt_and_both_sdk_clients(self):
        from langchain_openai import ChatOpenAI

        registered = self.route.__globals__["registered_model"]
        key = "synthetic-model-key-for-enrollment-testing"
        origin = "https://office-model.example"
        record = {"model_key_sha256": hashlib.sha256(key.encode()).hexdigest(), "origin": origin}
        digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode("ascii")).hexdigest()
        policy = {"model_endpoint_sha256": digest}

        def check(base=origin + "/v1", token=key, binding=policy, name="home-decision-9b"):
            model = ChatOpenAI(model=name, base_url=base, api_key=token)
            return registered(SimpleNamespace(model=model), binding)

        self.assertTrue(check())
        self.assertFalse(check(binding={}))
        self.assertFalse(check(binding={"model_endpoint_sha256": None}))
        self.assertFalse(check(name="other"))
        self.assertFalse(check(base="https://office-model.example.invalid/v1"))
        self.assertFalse(check(base=origin + "/another/v1"))
        self.assertFalse(check(token="another-synthetic-token-for-enrollment"))
        self.assertFalse(check(base="http://127.0.0.1:18769/v1"))
        model = ChatOpenAI(model="home-decision-9b", base_url=origin + "/v1", api_key=key)
        model.root_async_client.base_url = "https://other.example/v1"
        self.assertFalse(registered(SimpleNamespace(model=model), policy))

    def test_host_score_uses_raw_turn_and_current_reading_before_field_dispatch(self):
        from unittest.mock import Mock

        from langchain_core.messages import AIMessage, HumanMessage

        entry = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
        spec = importlib.util.spec_from_file_location("test_office_web_plugin", entry,
                                                      submodule_search_locations=[str(entry.parent)])
        module = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: module}))
        spec.loader.exec_module(module)
        scope = self.enterContext(patch.object(module, "scoped_advice", return_value=purpose_receipt("operate", "primary_on")))
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"test-authenticated-model-client-key" * 2)
        text = "打开办公室的演示灯"
        model = SimpleNamespace(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1",
                                invoke=Mock())
        advice = dict(mode="advice", model="home-decision-9b", executed=False, model_action="turn_on",
                      power_before=False, inference_ms=127)
        model.invoke.return_value = AIMessage(content=json.dumps(advice))
        request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id="turn")]})
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            self.binding.write_text(json.dumps(dict(actor="test-user", thread="test-thread", host="127.0.0.1",
                port=reserved.getsockname()[1], service_key="test", web_score_key_file=str(key))))
            with patch.object(module, "runtime_config", self.route.__globals__["runtime_config"]), patch.object(
                module, "read_status", return_value={"online": True, "power": False}
            ) as read:
                reply = module.route(request).result[0].content
                self.assertIn("turn_on", reply)
                self.assertIn("本条指令未发送到办公室", reply)
                read.assert_called_once()
                frame, original = model.invoke.call_args.args[0]
                self.assertEqual(original.content, text)
                self.assertEqual(json.loads(frame.content.split("\n", 1)[1]), {"online": True, "power": False})
                model.invoke.return_value = AIMessage(content=json.dumps({**advice, "power_before": True}))
                self.assertIn("未取得可核对", module.route(request).result[0].content)
                scope.return_value = purpose_receipt("operate", "named_power")
                named = "走廊灯7"
                raw = "劳驾让走廊灯7亮起来。"
                request.state["messages"] = [HumanMessage(content=raw, id="named-turn")]
                from datetime import UTC, datetime
                observed = datetime.now(UTC).isoformat()
                selection = dict(mode="advice", model="home-decision-9b", observed_at=observed,
                                 executed=False, target="办公室" + named, action="turn_on", inference_ms=2)
                registered = dict(name=named, bound=True, online=True, power=False, target_handle="a"*64)
                other = dict(name="柜灯", bound=True, online=True, power=False)
                model.invoke.return_value = AIMessage(content=json.dumps(selection))
                def current(_policy, *, named_inventory=False, named_lamp=None):
                    if named_inventory:
                        return module.named_lamp_snapshot([registered, other], observed)
                    self.assertEqual(named_lamp, named)
                    return registered
                read.side_effect = current
                self.assertIn("本条指令未发送到办公室", module.route(request).result[0].content)
                frame, original = model.invoke.call_args.args[0]
                self.assertEqual(original.content, raw)
                inventory = json.loads(frame.content.split("\n", 1)[1])
                self.assertEqual([r["label"] for r in inventory["devices"]], ["办公室" + named, "办公室柜灯"])
                self.assertEqual([r["display_name"] for r in inventory["devices"]], [named, "柜灯"])
                self.assertNotIn("target_handle", frame.content)
                self.assertNotIn("demo_lamp", inventory["devices"][1])
                registered["bound"] = False
                handle = registered.pop("target_handle")
                with patch.object(module, "request_lamp") as field:
                    self.assertIn("执行器未绑定这盏灯", module.route(request).result[0].content)
                    registered.update(bound=True, target_handle=handle)
                    for delta in (dict(target="另一盏灯"), dict(members=[named, "柜灯"]), dict(action="read"),
                                  dict(action="clarify"), dict(same_lamp_open=True), dict(observed_at="stale")):
                        model.invoke.return_value = AIMessage(content=json.dumps({**selection, **delta}))
                        with self.subTest(delta=delta):
                            module.route(request)
                            field.assert_not_called()
                    for primary_granted in (False, True):
                        policy = json.loads(self.binding.read_bytes())
                        policy.update(room_lamp_control=primary_granted, room_named_lamp_control=True,
                                      room_advice=False, status={"host": "127.0.0.1", "port": 18774})
                        self.binding.write_text(json.dumps(policy))
                        scope.return_value = purpose_receipt("operate", "primary_on")
                        model.invoke.return_value = AIMessage(content=json.dumps(selection))
                        module.route(request)
                        self.assertEqual(field.call_count, 1)
                        self.assertEqual(field.call_args.kwargs["room_named"]["name"], named)
                        self.assertEqual(field.call_args.kwargs["employee_text"], raw)
                        field.reset_mock()
                    policy["room_lamp_control"] = False
                    self.binding.write_text(json.dumps(policy))
                    model.invoke.return_value = AIMessage(content=json.dumps({**selection, "target": "办公室柜灯"}))
                    self.assertIn("未启用演示灯", module.route(request).result[0].content)
                    field.assert_not_called()

    def test_curtain_cannot_show_preview_or_a_different_position_as_current_advice(self):
        from langchain_core.messages import AIMessage, SystemMessage

        frame = SystemMessage(content='residential.curtain.observation.v1\n{"position":0}')
        reply = self.route.__globals__["curtain_reply"]
        result = {"mode": "advice", "model": "home-decision-9b", "position_before": 0, "executed": False}
        for bad in (
            {**result, "mode": "preview"},
            {**result, "position_before": 1},
            {**result, "executed": True},
        ):
            self.assertIn("未匹配", reply(AIMessage(content=json.dumps(bad)), frame).result[0].content)
        self.assertEqual(
            json.loads(reply(AIMessage(content=json.dumps(result)), frame).result[0].content), result
        )

    def test_receipt_loss_and_invalid_readbacks_never_report_success(self):
        requests = []
        response = None

        class Field(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if response is None:
                    return  # The request arrived, then the reply was lost.
                raw = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with HTTPServer(("127.0.0.1", 0), Field) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                good = dict(environment="fixture", status="applied", executed=True, power_after=True, gateway_ack=True)
                for response in (
                    None,
                    {},
                    [],
                    {**good, "environment": "unknown"},
                    {**good, "power_after": False},
                    {**good, "gateway_ack": 1},
                    {**good, "executed": None},
                    {**good, "status": "restored", "power_after": False},
                ):
                    self.assertIn("执行结果待核对", self.turn(server.server_port))
                response = good
                message, raw = self.turn(server.server_port).split("\n\n")
                self.assertIn("模拟设备 · 网关已读回开启，开灯指令已有网关确认", message)
                timing = json.loads(raw)["web_timing_ms"]
                self.assertEqual(set(timing), {"control_connect", "lamp_to_submit", "control_request"})
                self.assertTrue(all(type(ms) is int and ms >= 0 for ms in timing.values()))
                self.assertNotIn("web_timing_ms", requests[-1])
                for response in (
                    {**good, "gateway_ack": False, "executed": None},
                    {**good, "gateway_ack": False},
                    {k: v for k, v in good.items() if k != "gateway_ack"},
                ):
                    text, payload = self.turn(server.server_port).split("\n\n")
                    self.assertIn("网关已读回开启，开灯指令未获网关确认", text)
                    self.assertIsNone(json.loads(payload)["executed"])
                self.assertEqual(len(requests), 12)
            finally:
                server.shutdown()
                worker.join()

    def test_curtain_control_scores_original_turn_and_requires_current_position(self):
        self.enterContext(patch.dict(self.route.__globals__, scoped_advice=lambda *_: purpose_receipt("operate", "curtain_move")))
        from langchain_core.messages import AIMessage, HumanMessage
        from unittest.mock import Mock

        received = []

        class Field(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                body = dict(
                    environment="fixture",
                    status="position_observed",
                    message="m1",
                    requested_position=5,
                    position_before=0,
                    target_after=5,
                    position_after=0 if len(received) == 1 else 5,
                    model_action="set_position",
                    gateway_ack=True,
                    executed=True,
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

        with HTTPServer(("127.0.0.1", 0), Field) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                self.binding.write_text(
                    json.dumps(
                        dict(
                            actor="test-user",
                            thread="test-thread",
                            host="127.0.0.1",
                            port=server.server_port,
                            service_key="synthetic",
                            curtain_control=True,
                        )
                    )
                )
                text = "  帘子留百分之五的开度就好。"
                observation = dict(online=True, calibrated=True, position=0, target=0)
                self.enterContext(patch.dict(self.route.__globals__, read_status=lambda *a, **kw: observation))
                model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
                model.invoke.return_value = AIMessage(content=json.dumps(dict(mode="advice", model="home-decision-9b",
                    executed=False, inference_ms=3, model_action="set_position", position_before=0, proposed_position=5)))
                req = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id="m1")]})
                self.assertIn("待核对", self.route(req).result[0].content)
                self.assertIn("网关读回当前位置 5%", self.route(req).result[0].content)
                self.assertEqual(
                    received[0],
                    ("/curtain-turn", dict(actor="test-user", thread="test-thread", text=text, message="m1")),
                )
                self.assertEqual(model.invoke.call_args.args[0][-1].content, text)
            finally:
                server.shutdown()
                worker.join()

    def test_scoped_channel_resolves_raw_words_against_the_full_enrolled_inventory(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        g = self.route.__globals__
        raw = "  三号面板的第二个接点，帮我接通一下。 "
        row = dict(label="开关面板3", product_type=13, online=True, state={"channel_power": {"1": True, "2": False}})
        other = dict(label="灯1", product_type=3, online=True, state={"power": False})
        sample = dict(observed_at=datetime.now(UTC).isoformat(), devices=[row, other])
        valid = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=5,
                     target="开关面板3第2路触点", observed_at=sample["observed_at"], action="close_contact")
        field_score = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=3,
                           device_kind="panel_channel", device_index=3, channel=2, online=True,
                           contact_closed=False, model_action="close_contact")
        policy = dict(actor="test-user", thread="test-thread")
        self.binding.write_text(json.dumps(policy))
        msg = HumanMessage(content=raw, id="channel-test")
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        req = SimpleNamespace(model=model, state={"messages": [msg]})
        read = Mock(return_value=sample)
        transport = Mock(side_effect=AssertionError("no field operation for these cases"))
        def score(messages, **kwargs):
            system, user = messages
            self.assertEqual(user.content, raw)
            if system.content.startswith("residential.request.purpose.v1"):
                return AIMessage(content=json.dumps(purpose_receipt("operate", "channel_write")))
            if system.content.startswith("residential.channel.observation.v1"):
                self.assertEqual(json.loads(system.content.splitlines()[1])["channel"], 2)
                return AIMessage(content=json.dumps(field_score))
            if system.content.startswith("residential.room.observation.v4"):
                self.assertEqual(json.loads(system.content.splitlines()[1])["devices"], sample["devices"])
                return AIMessage(content=json.dumps({**valid, "target": "clarify", "action": "clarify"}))
            if system.content.startswith("residential.room.observation.v3"):
                self.assertEqual(json.loads(system.content.splitlines()[1])["devices"], sample["devices"])
                return AIMessage(content=json.dumps({**valid, "target": row["label"], "action": "close_contact"}))
            self.assertTrue(system.content.startswith("residential.room.observation.v2"))
            options = json.loads(system.content.splitlines()[1])["devices"]
            self.assertEqual([o["label"] for o in options], ["开关面板3第1路触点", "开关面板3第2路触点"])
            self.assertEqual([o["state"]["channel_power"] for o in options], [{"1": True}, {"2": False}])
            return AIMessage(content=json.dumps(valid))
        model.invoke.side_effect = score
        with patch.dict(g, read_status=read, request_channel_change=transport):
            for utterance in (raw, "闭合办公室开关面板3第2路触点"):
                raw = utterance
                req.state["messages"] = [HumanMessage(content=raw, id="channel-test")]
                reply = self.route(req).result[0].content
                self.assertIn("DGX 建议闭合", reply)
                self.assertIn("未向网关发令", reply)
            self.assertEqual(model.invoke.call_count, 10)
            read.assert_called_with(policy, room=True, room_properties=True, scoped_read=True)
            self.binding.write_text(json.dumps({**policy, "channel_control": True}))
            for change in ({"target": other["label"]}, {"target": "开关面板3第5路触点"}, {"action": "hold"},
                           {"target": "开关面板3第1路触点"}, {"observed_at": "2000-01-01T00:00:00Z"}):
                with patch.dict(valid, change):
                    self.route(req)
            for change in ({"device_index": False}, {"channel": 1}, {"contact_closed": True}, {"model_action": "open_contact"}):
                with patch.dict(field_score, change):
                    self.route(req)
            transport.assert_not_called()
            read.return_value = "现场拒绝查询"
            model.invoke.reset_mock()
            self.assertEqual(self.route(req).result[0].content, "现场拒绝查询")
            self.assertEqual(model.invoke.call_count, 1)

    def test_two_selected_contacts_cannot_dispatch_a_single_write(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock

        g = self.route.__globals__
        row = dict(label="开关面板3", product_type=13, online=True, state={"channel_power": {"1": False, "2": False}})
        sample = dict(devices=[row], observed_at=datetime.now(UTC).isoformat())
        ranked = Mock(side_effect=[dict(action="close_contact", target="开关面板3第2路触点"),
                                   dict(action="close_contact", target="group")])
        send = Mock()
        with patch.dict(g, registered_model=lambda *_: True, score_room=ranked, score_channel_target=send):
            answer = g["scoped_contact_turn"](None, {}, "两路都合上", "m", sample)
            self.assertIn("没有改变触点", answer.result[0].content)
            self.assertEqual([c.args[2] for c in ranked.call_args_list], ["两路都合上"] * 2)
            send.assert_not_called()

    def test_contact_catalog_over_capacity_scores_the_full_physical_room(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock

        g = self.route.__globals__
        rows = [dict(label=f"开关面板{i}", product_type=13, online=True,
                     state={"channel_power": {str(n): False for n in range(1, 7)}}) for i in range(1, 4)]
        sample = dict(devices=rows, observed_at=datetime.now(UTC).isoformat())
        decision = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=3,
                        target=rows[-1]["label"], action="close_contact",
                        room_contact={"channel": 6, "before": False, "goal": True})
        scored = Mock(return_value=decision)
        send = Mock(return_value="fixture")
        with patch.dict(g, registered_model=lambda *_: True, score_room=scored, request_channel_change=send):
            g["scoped_contact_turn"](None, {"channel_control": True}, "让三号面板第六路接通", "m", sample)
            self.assertIs(scored.call_args.args[1], sample)
            self.assertEqual(send.call_args.args[3:6], (rows[-1]["label"], 6, True))
            send.reset_mock()
            g["scoped_contact_turn"](None, {"channel_control": True}, "同一句", "m", sample,
                                     expected=(rows[0]["label"], "close_contact"))
            send.assert_not_called()

    def test_enrolled_channel_sends_a_bound_score_and_checks_sibling_readback(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        entry = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
        spec = importlib.util.spec_from_file_location(
            "office_channel_test_plugin", entry, submodule_search_locations=[str(entry.parent)]
        )
        module = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: module}))
        spec.loader.exec_module(module)
        self.enterContext(patch.object(module, "scoped_advice", return_value=purpose_receipt("operate", "channel_write")))
        scores = importlib.import_module(spec.name + ".lamp_score_receipt")
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"private-synthetic-channel-key" * 2)
        digest = "a" * 64
        text = "  帮我接通三号面板的第二路。 "
        model = SimpleNamespace(
            model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1", invoke=Mock()
        )
        req = SimpleNamespace(
            model=model, state={"messages": [HumanMessage(content=text, id="test-channel-message")]}
        )
        from datetime import UTC, datetime
        row = dict(label="开关面板3", product_type=13, online=True, state={"channel_power": {"1": True, "2": False}})
        sample = dict(devices=[row], observed_at=datetime.now(UTC).isoformat())
        def score(messages, **kwargs):
            frame, original = messages
            self.assertEqual(original.content, text)
            if frame.content.startswith("residential.room.observation.v2"):
                result = dict(observed_at=sample["observed_at"], target="开关面板3第2路触点", action="close_contact")
            elif frame.content.startswith("residential.room.observation.v4"):
                result = dict(observed_at=sample["observed_at"], target="clarify", action="clarify")
            elif frame.content.startswith("residential.room.observation.v3"):
                result = dict(observed_at=sample["observed_at"], target=row["label"], action="close_contact")
            else:
                self.assertTrue(frame.content.startswith("residential.channel.observation.v1"))
                result = dict(device_kind="panel_channel", device_index=3, channel=2, online=True,
                              contact_closed=False, model_action="close_contact")
            return AIMessage(content=json.dumps(dict(result, mode="advice", model="home-decision-9b",
                                                    executed=False, inference_ms=247)))
        model.invoke.side_effect = score
        requests = []

        class Field(BaseHTTPRequestHandler):
            def do_POST(self):
                incoming = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers["Authorization"], incoming))
                result = dict(
                    message=incoming["message"],
                    label="开关面板3",
                    channel=2,
                    requested_closed=True,
                    contact_after=True,
                    contact_before=False,
                    model_action="close_contact",
                    executed=True,
                    gateway_ack=True,
                    other_contacts_unchanged=len(requests) == 1,
                    status="contact_observed",
                    environment="fixture",
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(result).encode())

        with HTTPServer(("127.0.0.1", 0), Field) as server:
            self.binding.write_text(
                json.dumps(
                    dict(
                        actor="test-user",
                        thread="test-thread",
                        channel_control=True,
                        channel_policy_sha256=digest,
                        channel_web_score_key_file=str(key),
                        host="127.0.0.1",
                        port=server.server_port,
                        service_key="transport",
                    )
                )
            )
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                with (
                    patch.object(module, "runtime_config", self.route.__globals__["runtime_config"]),
                    patch.object(module, "read_status", return_value=sample),
                ):
                    self.assertIn("网关已确认本条指令", module.route(req).result[0].content)
                    self.assertIn("尚未取得可核对", module.route(req).result[0].content)
            finally:
                server.shutdown()
                worker.join()
        path, auth, posted = requests[0]
        self.assertEqual((path, auth), ("/channel-turn", "Bearer transport"))
        signed = posted.pop("advice")
        self.assertEqual(
            posted, dict(actor="test-user", thread="test-thread", message="test-channel-message", text=text)
        )
        ctx = scores.policy_context(**posted, policy_digest=digest)
        self.assertEqual(scores.verify_channel(key, signed, ctx)["model_action"], "close_contact")

    def test_readable_room_properties_reach_the_model_without_a_write_grant(self):
        from datetime import datetime, timezone
        from langchain_core.messages import AIMessage, HumanMessage
        from unittest.mock import Mock

        requests = []
        row = dict(label="开关面板1", product_type=13, online=True, state={"backlight_on": True})
        modes = {"/room-property-observation": 200, "/room-observation": 200}
        class Field(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(self.path)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(modes[self.path])
                self.end_headers()
                if modes[self.path] == 200:
                    device = row if self.path == "/room-property-observation" else {**row, "state": {}}
                    self.wfile.write(json.dumps(dict(request_id=body["request_id"], devices=[device],
                        observed_at=datetime.now(timezone.utc).isoformat())).encode())
            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Field) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                self.binding.write_text(json.dumps(dict(actor="test-user", thread="test-thread", room_advice=True,
                    status={"host": "127.0.0.1", "port": server.server_port, "service_key": "fixture"})))
                text = "把面板上的小指示灯关了吧"
                def decide(messages, *, config):
                    self.assertIn(self.route.__globals__["TAG_NOSTREAM"], config["tags"])
                    self.assertEqual(messages[-1].content, text)
                    if modes["/room-property-observation"] == 403:
                        self.assertEqual(messages[0].content, "residential.request.purpose.v1\n{}")
                        return AIMessage(content=json.dumps(purpose_receipt("operate", "channel_write")))
                    snapshot = json.loads(messages[0].content.split("\n", 1)[1])
                    state = snapshot["devices"][0]["state"]
                    self.assertEqual(state, {"backlight_on": True} if modes["/room-property-observation"] == 200 else {})
                    action = "backlight_off" if state.get("backlight_on") else "clarify"
                    target = "clarify" if action == "clarify" else row["label"]
                    return AIMessage(content=json.dumps(dict(model="home-decision-9b", mode="advice", executed=False,
                        observed_at=snapshot["observed_at"], target=target, action=action, act_now=True, inference_ms=2)))
                model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
                model.invoke.side_effect = decide
                request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id="indicator")]})
                writer = Mock()
                with patch.dict(self.route.__globals__, {"request_property": writer}):
                    for code, expected, paths in [
                        (200, "本次为预览", ["/room-property-observation"]),
                        (404, "请说明", ["/room-property-observation", "/room-observation"]),
                        (403, "读取授权", ["/room-property-observation"]),
                    ]:
                        requests.clear()
                        modes["/room-property-observation"] = code
                        with self.subTest(status=code):
                            reply = self.route(request).result[0]
                            self.assertIn(expected, reply.content)
                            timing = reply.response_metadata["office_room_timing"]
                            keys = {"entered_at_ms", "total_ms", "before_room_read", "room_read"}
                            model_stage = "purpose_model" if code == 403 else "room_model"
                            keys.update({model_stage, model_stage + "_inference_ms"})
                            self.assertEqual(set(timing), keys)
                            self.assertEqual(timing[model_stage + "_inference_ms"], 2)
                            self.assertTrue(all(type(value) is int and value >= 0 for value in timing.values()))
                            self.assertEqual(requests, paths)
                            writer.assert_not_called()
                    self.assertEqual(model.invoke.call_count, 3)
            finally:
                server.shutdown()
                worker.join()

    def test_room_reports_only_the_contact_or_indicator_selected_by_the_model(self):
        from datetime import UTC, datetime
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage

        g = self.route.__globals__
        stamp = datetime.now(UTC).isoformat()
        row = dict(label="面板", product_type=13, online=True,
                   state={"channel_power": {"1": True, "2": False}, "backlight_on": True})
        room = dict(devices=[row], observed_at=stamp)
        req = SimpleNamespace(model=SimpleNamespace(model_name="home-decision-9b",
            openai_api_base="http://127.0.0.1:18769/v1"))
        for fields, raw, expected, excluded in (
            ({"channel": 2}, "那第二个接点怎样？", "第 2 路触点断开", "背光"),
            ({"panel_part": "backlight"}, "面板的定位小灯亮着吗？", "背光已开启", "第 1 路"),
            ({"channel": True}, "查询通道", "未取得", "闭合"),
        ):
            with self.subTest(raw=raw):
                result = dict(mode="advice", model="home-decision-9b", target="面板", action="read",
                              observed_at=stamp, inference_ms=9, executed=False, **fields)
                req.model.invoke = Mock(return_value=AIMessage(content=json.dumps(result)))
                read = Mock(return_value=room)
                with patch.dict(g, read_status=read):
                    reply = g["route_room"](req, {}, raw, "test-read", []).result[0]
                self.assertIn(expected, reply.content)
                self.assertNotIn(excluded, reply.content)
                self.assertEqual(req.model.invoke.call_args.args[0][-1].content, raw)
                read.assert_called_once()

    def test_backlight_query_reads_again_after_model_selects_the_panel(self):
        from langchain_core.messages import AIMessage
        from unittest.mock import Mock

        functions = self.route.__globals__
        panel = dict(label="开关面板3", product_type=13, online=True, state={"channel_power": {"1": True}})
        snap = {"devices": [panel], "observed_at": "2026-12-01T10:00:00+00:00"}
        selected = dict(mode="advice", model="home-decision-9b", target=panel["label"],
                        action="read", observed_at=snap["observed_at"], inference_ms=12, executed=False)
        model = SimpleNamespace(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1",
                                invoke=Mock(return_value=AIMessage(content=json.dumps(selected))))
        request = SimpleNamespace(model=model)
        query = ("panel", panel["label"], None, "read_panel_state")
        text = "查看开关面板3的背光状态"
        for state, expected in (({"backlight_on": False}, "背光已关闭"), ({"backlight_on": True}, "背光已开启"),
                                ({"channel_power": {"1": True}}, "尚无有效"), ({"backlight_on": 1}, "尚无有效")):
            answer = functions["device_readback"]([{**panel, "state": state}], query, "12:00:00")
            with patch.dict(functions, {"read_status": Mock(side_effect=[snap, answer])}):
                result = functions["route_room"](request, {}, text, "test-query", [])
                self.assertIn(expected, result.result[0].content)
                functions["read_status"].assert_called_with({}, all_devices=True, query=query)
                self.assertEqual(model.invoke.call_args.args[0][-1].content, text)

        from datetime import datetime, timezone
        current = datetime.now(timezone.utc).isoformat()
        panel = {**panel, "state": {"channel_power": {"1": True, "2": False}, "backlight_on": False}}
        selected["observed_at"] = current
        for text in ("这个面板的小指示灯亮着吗？", "开关面板3当前状态怎么样？"):
            model.invoke.return_value = AIMessage(content=json.dumps(selected))
            fresh = Mock(return_value={"devices": [panel], "observed_at": current})
            with patch.dict(functions, {"read_status": fresh}):
                result = functions["route_room"](request, {}, text, "test-panel-read", [])
            self.assertIn("背光已关闭", result.result[0].content)
            self.assertIn("第 1 路触点闭合，第 2 路触点断开", result.result[0].content)
            fresh.assert_called_once_with({}, room=True, room_properties=True, timing_out={})
            self.assertEqual(model.invoke.call_args.args[0][-1].content, text)

        selected["action"] = "keep"
        model.invoke.return_value = AIMessage(content=json.dumps(selected))
        for online, state, expected in [
            (True, panel["state"], "背光已关闭，第 1 路触点闭合，第 2 路触点断开"),
            (True, {}, "尚无有效的背光读数"),
            (False, panel["state"], "在线状态未确认"),
        ]:
            fresh = Mock(return_value={"devices": [{**panel, "online": online, "state": state}], "observed_at": current})
            writer = Mock(side_effect=AssertionError("keep cannot write"))
            with patch.dict(functions, {"read_status": fresh, "request_channel_change": writer}):
                result = functions["route_room"](request, {}, text, "test-keep", []).result[0].content
            self.assertIn("住宅模型选择保持当前状态", result)
            self.assertIn(expected, result)
            if online:
                self.assertIn("网关读取时间", result)
            fresh.assert_called_once_with({}, room=True, room_properties=True, timing_out={})
            writer.assert_not_called()

    def test_room_clarification_lists_only_the_selected_online_panels_channels(self):
        from datetime import datetime, timezone
        from langchain_core.messages import AIMessage
        from unittest.mock import Mock

        ns = self.route.__globals__
        stamp = datetime.now(timezone.utc).isoformat()
        panel = dict(product_type=13, online=True, label="开关面板2", state={"channel_power": {"1": True, "2": False}})
        other = dict(product_type=7, online=True, label="继电器1", state={"channel_power": {"1": True}})
        receipt = dict(mode="advice", model="home-decision-9b", executed=False, target=panel["label"],
                       action="clarify", observed_at=stamp, inference_ms=7)
        model = SimpleNamespace(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1",
                                invoke=Mock(return_value=AIMessage(content=json.dumps(receipt))))
        request = SimpleNamespace(model=model)
        for online in (True, False):
            snapshot = {"devices": [{**panel, "online":online},other], "observed_at":stamp}
            with patch.dict(ns, {"read_status":Mock(return_value=snapshot)}):
                reply = ns["route_room"](request, {}, "那块面板上第六路呢？", "m", []).result[0].content
            self.assertEqual("开关面板2登记第1、2路" in reply, online)
            self.assertNotIn("继电器1", reply)

    def test_scoped_query_scores_original_words_against_registered_devices(self):
        from datetime import datetime, timezone
        from langchain_core.messages import AIMessage
        from unittest.mock import Mock

        functions = self.route.__globals__
        now = datetime.now(timezone.utc).isoformat()
        sensor = dict(label="移动照度传感器1", product_type=138, online=True,
                      state={"illuminance_lux": 0, "motion_detected": False})
        panel = dict(label="开关面板2", product_type=13, online=True,
                     state={"channel_power": {"1": True, "2": False}, "backlight_on": False})
        lamp = dict(label="阅读灯", product_type=3, online=True, state={"power": True})
        observation = {"devices": [sensor, lamp, panel], "observed_at": now}
        model = SimpleNamespace(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1",
                                invoke=Mock())
        request = SimpleNamespace(model=model)
        policy = {"room_advice": False}
        cases = [
            ("查看办公室移动照度传感器1的照度", sensor["label"], "read_lux", {}, "0 勒克斯"),
            ("这儿现在有多亮呀？", sensor["label"], "read_lux", {}, "0 勒克斯"),
            ("刚才感应到有人经过没有？", sensor["label"], "read_motion", {}, "未检测到移动"),
            ("查询办公室开关面板2第2路的开关状态", panel["label"], "read", {"channel":2}, "第 2 路触点断开"),
            ("第二个面板，二号接点现在合着吗", panel["label"], "read", {"panel_part":"channel","channel":2}, "第 2 路触点断开"),
            ("墙上小指示灯现在亮吗", panel["label"], "read", {"panel_part":"backlight"}, "背光已关闭"),
            ("另一个房间的面板呢", "未登记", "read", {}, "未取得"),
            ("第六路呢", panel["label"], "clarify", {}, "登记第1、2路"),
            ("再看一下", lamp["label"], "read", {}, "未取得"),
            ("再看一下", panel["label"], "close_contact", {}, "未取得"),
            ("再看一下", panel["label"], "read", {"channel":0}, "未取得"),
        ]
        get_snapshot = Mock(return_value=observation)
        with patch.dict(functions, {"read_status":get_snapshot}):
            for text, target, action, fields, expected in cases:
                receipt = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=2,
                               observed_at=now, target=target, action=action, **fields)
                model.invoke.side_effect = [
                    AIMessage(content=json.dumps(purpose_receipt("read", "unsupported" if text == "墙上小指示灯现在亮吗" else "sensor_or_channel"))),
                    AIMessage(content=json.dumps(receipt))]
                answer = functions["route_individual"](request, policy, text, "m", []).result[0].content
                self.assertIn(expected,answer)
                purpose, reading = model.invoke.call_args_list[-2:]
                self.assertEqual([purpose.args[0][-1].content,reading.args[0][-1].content],[text,text])
                frame = json.loads(reading.args[0][0].content.splitlines()[1])
                self.assertEqual(frame["devices"], [sensor,panel])
            get_snapshot.assert_called_with(policy,room=True,room_properties=True,scoped_read=True)
            with patch.dict(functions, {"room_sample_current": lambda _:False}):
                model.invoke.side_effect = [AIMessage(content=json.dumps(receipt))]
                self.assertIn("过期",functions["scoped_device_read"](request,policy,"读一下").result[0].content)
            get_snapshot.return_value = {"devices":[sensor,sensor],"observed_at":now}
            model.invoke.side_effect = [AIMessage(content=json.dumps({**receipt,"target":sensor["label"],"action":"read_lux"}))]
            self.assertIn("未取得",functions["scoped_device_read"](request,policy,"读一下").result[0].content)

    def test_scoped_read_uses_existing_field_grant_for_old_snapshot_schema(self):
        from datetime import datetime, timezone
        from unittest.mock import Mock

        functions = self.route.__globals__
        paths = []
        status = [404,404,200]
        sensor = {"label":"移动照度传感器1","online":True,"state":{"illuminance_lux":0}}
        data = [sensor, {"label":"灯3","online":True,"state":{"power":False}}]

        def connection(*args, **kwargs):
            conn = Mock()
            def submit(method,path,body,headers):
                body = json.loads(body)
                self.assertEqual((body["actor"],body["thread"]), ("u","t"))
                self.assertEqual(headers["Authorization"],"Bearer demo")
                paths.append(path)
                packet = dict(devices=data, observed_at=datetime.now(timezone.utc).isoformat(), request_id=body["request_id"])
                conn.getresponse.return_value = Mock(status=status.pop(0),read=Mock(return_value=json.dumps(packet).encode()))
            conn.request.side_effect = submit
            return conn
        with patch.object(functions["http"].client,"HTTPConnection",side_effect=connection):
            policy = {"actor":"u","thread":"t","status":{"host":"localhost","port":10,"service_key":"demo"}}
            def read():
                return functions["read_status"](policy, room=True, room_properties=True, scoped_read=True)
            self.assertEqual(read()["devices"], [{**sensor,"product_type":138}])
            self.assertEqual(paths,["/room-property-observation","/room-observation","/site-observations"])
            paths.clear()
            status.append(403)
            self.assertIn("授权",read())
            self.assertEqual(paths,["/room-property-observation"])


if __name__ == "__main__":
    unittest.main()
