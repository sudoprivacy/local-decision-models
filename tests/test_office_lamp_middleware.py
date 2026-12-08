"""Transport regressions for the MossWork plug-in, run in its deployed runtime."""

import hashlib
import importlib.util
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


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
        self.enterContext(patch.dict(os.environ, {"MOSSWORK_LAMP_BINDING": str(self.binding)}))
        cfg = {"configurable": {"thread_id": "test-thread", "user": "test-user"}}
        self.enterContext(patch.dict(self.route.__globals__, {"runtime_config": lambda _: cfg}))

    def turn(self, port):
        # Field transport tests below exercise socket and ACK handling after the model decision.
        policy = dict(actor="test-user", thread="test-thread", host="127.0.0.1", port=port, service_key="test")
        return self.route.__globals__["request_lamp"](None, policy, "test-turn", [], "打开办公室演示灯").result[0].content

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
        self.assertEqual(json.loads(frame.content.split("\n",1)[1]),snap)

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
                self.assertEqual(json.loads(system.content.split("\n",1)[1]), snapshot)
            model.invoke.return_value = AIMessage(content=json.dumps({**answer, "target": "group", "action": "turn_on"}))
            self.assertIn("未启用批量控制", ask("把所有的灯都点亮"))
            read.return_value = "现场拒绝整房读取"
            count = model.invoke.call_count
            self.assertEqual(ask("办公室都有哪些设备？"), "现场拒绝整房读取")
            model.invoke.return_value = AIMessage(content=json.dumps(answer))
            self.binding.write_text(json.dumps({**policy, "room_advice": False}))
            read.return_value = snapshot
            self.assertIn("1 台已登记设备", ask("办公室都有哪些设备？"))
            read.assert_called_with({**policy, "room_advice": False}, single_room=True)
            count += 1
            self.binding.write_text(json.dumps({"actor":"test-user","thread":"test-thread"}))
            read.return_value = "现场只读查询尚未接通，当前灯态未知。"
            self.assertIn("尚未接通", ask("办公室都有哪些设备？"))
            self.assertEqual(model.invoke.call_count, count)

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
                        "move_curtain": write, "channel_advice": write, "request_property": write}):
            reply = self.route(request).result[0].content
            self.assertIn("2 台", reply)
            self.assertIn("台灯（灯1）、窗帘1", reply)
            self.assertIn(snapshot["observed_at"], reply)
            self.assertNotIn("虚构设备", reply)
            self.assertEqual(self.route(request).result[0].content, "现场拒绝查询")
        self.assertEqual(model.invoke.call_count, 1)
        system, user = model.invoke.call_args.args[0]
        self.assertEqual(system.content.split("\n", 1)[0], "residential.room.observation.v4")
        self.assertEqual(user.content, text)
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
                score.return_value = AIMessage(content=json.dumps({**answer, "target":"confirm_plan","action":"confirm_plan"}))
                self.assertIn("没有有效", ns["route_room"](object(), {}, confirm, "reply", []).result[0].content)
                self.assertEqual(score.call_args.args[2], confirm)
        self.assertEqual(score.call_count, 3)
        dispatch.assert_not_called()

    def test_room_schema_errors_do_not_resubmit_or_execute(self):
        from unittest.mock import Mock
        import httpx
        from langchain_core.messages import AIMessage
        from openai import BadRequestError

        ns = self.route.__globals__
        snap = {"devices": [], "observed_at": "2026-01-01T00:00:00Z"}
        legacy = "unsupported residential observation schema"
        for detail in (legacy, "invalid room receipt"):
            for enrolled in (False, True):
                with self.subTest(detail=detail, enrolled=enrolled):
                    response = httpx.Response(400, request=httpx.Request("POST", "http://localhost/v1/chat/completions"))
                    score = Mock(side_effect=BadRequestError(detail, response=response, body={"message": detail}))
                    with patch.dict(ns, {"registered_model": lambda *_: True, "read_status": Mock(return_value=snap),
                                         "score_advice": score}):
                        reply = ns["route_room"](object(), {"room_batch_control": enrolled}, "查设备", "m", []).result[0]
                    score.assert_called_once()
                    self.assertEqual(score.call_args.args[2], "查设备")
                    self.assertIn("需要升级" if detail == legacy else "未接受", reply.content)

    def test_room_open_requires_the_bound_lamp_to_be_online_and_off(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        namespace = self.route.__globals__
        text = "打开办公室的演示灯"
        lamp = dict(label="合成演示灯", product_type=3, online=True, demo_lamp=True, state={"power": False})
        other = {**lamp, "label": "合成旁灯"}
        other.pop("demo_lamp")
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        dispatch = Mock()
        snapshot = {"observed_at": "2026-01-01T00:00:00+00:00", "devices": [lamp, other]}
        policy = dict(actor="test-user", thread="test-thread", room_advice=True,
                      room_lamp_control=True, web_score_key_file="fixture")

        def check(utterance, target, action, settings):
            self.binding.write_text(json.dumps(settings))
            model.invoke.return_value = AIMessage(content=json.dumps(dict(
                model="home-decision-9b", mode="advice", observed_at=snapshot["observed_at"], executed=False,
                inference_ms=1, target=target, action=action, act_now=(utterance == text),
            )))
            request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=utterance, id="open")]})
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
            self.assertIn("与原话中点名的设备不一致", check(text, lamp["label"], "turn_on", policy).result[0].content)
            dispatch.assert_not_called()
        for power, reason in [(True, "已开启"), (False, "电源已关闭")]:
            with patch.dict(lamp, state={"power": power}):
                reply = check(text, lamp["label"], "keep", policy)
                self.assertIn(reason, reply.result[0].content)
                self.assertIn(snapshot["observed_at"], reply.result[0].content)
                dispatch.assert_not_called()
        for settings, selected, changed, reason in [
            ({**policy, "room_lamp_control": False}, lamp, {}, "未启用该灯的写入"),
            ({**policy, "web_score_key_file": ""}, lamp, {}, "尚未配置写入所需的评分签名"),
            (policy, other, {}, "与原话中点名的设备不一致"),
            (policy, lamp, {"online": False}, "在线状态未确认"),
            (policy, lamp, {"state": {"power": None}}, "有效开关读数"),
            (policy, lamp, {"state": {"power": True}}, "已开启"),
        ]:
            with self.subTest(reason=reason), patch.dict(lamp, changed):
                reply = check(text, selected["label"], "turn_on", settings)
                self.assertIn(reason, reply.result[0].content)
                dispatch.assert_not_called()
        check(text, lamp["label"], "turn_on", policy)
        self.assertEqual(dispatch.call_args.args[2:], ("open", [], "打开办公室演示灯"))
        self.assertEqual(dispatch.call_args.kwargs, {"recheck_open": True, "room_named": None, "user_text": text})

    def test_group_proposal_confirmation_and_recovery_references_in_the_employee_route(self):
        import re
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

        def device(_request, _policy, child, _history, command, *, restore_reference=None, room_named=None, user_text=None):
            name = command.split("办公室")[1]
            goal = command.startswith("打开")
            if goal:
                self.assertEqual(room_named, {**bindings[name], "name": name, "power": False, "online": True})
            else:
                self.assertIsNone(room_named)
            self.assertEqual(user_text, "打开办公室所有灯带" if goal else "关闭办公室所有灯带")
            calls.append((name, child, restore_reference))
            next(r for r in rows if r["display_name"] == name)["state"]["power"] = goal
            item = dict(message=child, status="applied" if goal else "restored", executed=True, gateway_ack=True,
                        lamp_name=name, target_handle=bindings[name]["target_handle"])
            if goal:
                item["restore_ref"] = child
            return mod.chat_reply("现场回执\n\n" + json.dumps(item))

        previews = {}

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
            previews[message] = AIMessage(content=reply)
            model.invoke.return_value = AIMessage(content=json.dumps({**result, "target":"confirm_plan","action":"confirm_plan"}))
            return "那就照清单执行 " + re.search(r"确认码 ([a-f0-9]{16})", reply)[1]

        with patch.object(mod, "read_status", read), patch.object(mod, "request_lamp", device):
            approval = propose("打开办公室所有灯带", True, "open-all")
            self.assertEqual(calls, [])
            self.assertIn("没有有效", mod.route_room(request, {**policy,"thread":"other"}, approval, "x", []).result[0].content)
            self.assertEqual(calls, [])
            previous = HumanMessage(content="打开办公室所有灯带", id="open-all")
            for unrelated in ([], [previous, AIMessage(content="请确认")],
                              [HumanMessage(content="无关", id="other"), previews["open-all"]]):
                self.assertIn("没有有效", mod.route_room(request, policy, "确认执行", "x", unrelated).result[0].content)
            self.assertEqual(calls, [])
            out = mod.route_room(request, policy, "没问题，就照清单做", "confirm1", [previous, previews["open-all"]]).result[0].content
            self.assertEqual(out.count("网关已确认并读回"), 2)
            self.assertEqual(mod.route_room(request, policy, approval, "repeat", []).result[0].content.count("没有有效"), 1)
            self.assertEqual(len(calls), 2)
            original = {name: child for name, child, _ in calls}
            close = propose("关闭办公室所有灯带", False, "close-all")
            old = AIMessage(content="", additional_kwargs={"office_lamp_restore_ref": "older",
                                                         "office_lamp_target": bindings["灯带1"]["target_handle"]})
            with patch.object(mod, "room_sample_current", return_value=False):
                out = mod.route_room(request, policy, close, "confirm2", [old, previous, previews["open-all"], HumanMessage(content="没问题，就照清单做", id="confirm1")]).result[0].content
            self.assertEqual(out.count("网关已确认并读回"), 2)
            self.assertEqual({name: ref for name, _, ref in calls[2:]}, original)
            self.assertFalse(any(r["state"]["power"] for r in rows))
            model.invoke.return_value = AIMessage(content=json.dumps(dict(
                mode="advice", executed=False, observed_at=snap["observed_at"], model="home-decision-9b",
                inference_ms=1, target="group", action="turn_off", group="全部灯带", members=["灯1", "灯2"])))
            def close_group(message):
                return mod.route_room(request, policy, "关掉所有灯带", message, []).result[0].content

            count = model.invoke.call_count
            unchanged = close_group("all-off")
            self.assertIn("灯带1、灯带2共 2 项，网关读回均已关闭", unchanged)
            self.assertIn(snap["observed_at"], unchanged)
            self.assertNotIn("确认码", unchanged)
            self.assertEqual(model.invoke.call_count, count + 1)
            self.assertEqual(model.invoke.call_args.args[0][1].content, "关掉所有灯带")
            # A replay cannot turn an observation into a new write proposal.
            rows[0]["state"]["power"] = True
            self.assertEqual(close_group("all-off"), unchanged)
            mixed = close_group("mixed")
            self.assertIn("待确认", mixed)
            rows[0]["state"]["power"] = False
            self.assertEqual(close_group("mixed"), mixed)
            with patch.object(mod, "room_sample_current", return_value=False):
                self.assertIn("待确认", close_group("old-read"))
            with patch.dict(bindings, {"灯带1": {"bound": False}}):
                self.assertIn("待确认", close_group("missing-binding"))
            with patch.dict(bindings, {"灯带1": {"bound": True}}):
                self.assertIn("待确认", close_group("missing-handle"))
                with patch.dict(rows[0], {"demo_lamp": True}):
                    self.assertIn("均已关闭", close_group("primary-and-additional"))
            stale = propose("打开所有灯带", True, "expire")
            rows[1]["online"] = False
            self.assertIn("整批未发送", mod.route_room(request, policy, stale, "c3", []).result[0].content)
            self.assertEqual(len(calls), 4)

    def test_group_contact_observation_requires_every_enrolled_channel_at_the_requested_state(self):
        from datetime import datetime, timezone
        from unittest.mock import Mock

        from langchain_core.messages import AIMessage

        ns = self.route.__globals__
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(self.binding.parent)}))
        contacts = {"1": False, "2": False}
        row = dict(label="双路继电器1", product_type=7, online=True, state={"channel_power": contacts})
        snap = dict(observed_at=datetime.now(timezone.utc).isoformat(), devices=[row])
        result = dict(mode="advice", executed=False, observed_at=snap["observed_at"], model="home-decision-9b",
                      target="group", action="open_contact", group="全部双路继电器", members=[row["label"]], inference_ms=5)
        policy = dict(actor="employee", thread="room", room_batch_control=True, channel_control=True,
                      room_batch_contacts=[[row["label"], 1], [row["label"], 2]])
        score = Mock(return_value=AIMessage(content=json.dumps(result)))
        with patch.dict(ns, {"registered_model": lambda *_: True, "read_status": lambda *a, **k: snap,
                             "score_advice": score}):
            def ask(message):
                return ns["route_room"](object(), policy, "断开所有继电器触点", message, []).result[0].content

            self.assertIn("共 2 项，网关读回均已断开", ask("no-change"))
            contacts["2"] = True
            self.assertIn("待确认", ask("one-closed"))
            policy["room_batch_contacts"].pop()
            self.assertIn("尚未全部核实", ask("partial-grant"))
            self.assertEqual(score.call_count, 3)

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
                      target="窗帘1", action="open", act_now=True, observed_at=read["observed_at"])
        reply = AIMessage(content=json.dumps(actual))
        with patch.dict(mod, {"registered_model": lambda *_: True, "read_status": Mock(return_value=read),
                              "score_advice": Mock(return_value=reply), "move_curtain": Mock()}):
            result = mod["route_room"](request, policy, "把窗帘打开", "test-curtain", [])
            self.assertIn("0%、5%", result.result[0].content)
            self.assertEqual(request.model.invoke.call_count, 0)  # the patched score_advice made the only decision
            mod["move_curtain"].assert_not_called()

    def test_power_preview_can_be_followed_by_a_separate_scored_employee_turn(self):
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage, HumanMessage

        lamp = dict(label="色温灯2", display_name="筒灯", product_type=3, online=True,
                    demo_lamp=True, state={"power": False})
        snapshot = dict(observed_at="2026-01-01T00:00:00+00:00", devices=[lamp])
        policy = dict(actor="test-user", thread="test-thread", room_advice=True,
                      room_lamp_control=True, web_score_key_file="fixture")
        self.binding.write_text(json.dumps(policy))
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        state = dict(mode="advice", model="home-decision-9b", observed_at=snapshot["observed_at"],
                     target=lamp["label"], action="turn_on", executed=False, inference_ms=3)
        dispatch = Mock(return_value=self.route.__globals__["chat_reply"]("field receipt"))
        request = SimpleNamespace(model=model, state={"messages": []})
        write_now = "麻烦把办公室的筒灯打开一下。"
        cases = [
            ("怎么打开办公室筒灯？", state),  # a suggested action without immediate intent
            ("晚一点再开筒灯", {**state,"action":"future_rule","target":"future_rule"}),
            ("把筒灯和灯带1一起打开。", {**state,"act_now":True}),
            (write_now, {**state,"act_now":True}),
        ]
        adjacent = dict(label="色温灯1", display_name="灯带1", product_type=3, online=True, state={"power":False})
        with patch.dict(self.route.__globals__, {"read_status": Mock(return_value={**snapshot,"devices":[lamp,adjacent]}),
                                                 "request_lamp": dispatch}):
            for index,(text,scored) in enumerate(cases):
                model.invoke.return_value = AIMessage(content=json.dumps(scored))
                request.state["messages"] = [HumanMessage(content=text,id=str(index))]
                answer = self.route(request).result[0].content
                self.assertEqual(model.invoke.call_args.args[0][-1].content, text)
                if text == write_now:
                    self.assertEqual(answer, "field receipt")
                    dispatch.assert_called_once()
                    self.assertEqual(dispatch.call_args.kwargs["user_text"], text)
                else:
                    dispatch.assert_not_called()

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
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        sample = {"observed_at":"2026-12-01T10:00:00Z","devices":[dict(
            label="演示灯", product_type=3, demo_lamp=True, online=True, state={"power":True})]}
        model.invoke.return_value = AIMessage(content=json.dumps(dict(mode="advice",model="home-decision-9b",
            target="演示灯",action="turn_off",act_now=True,observed_at=sample["observed_at"],inference_ms=14,executed=False)))
        request = SimpleNamespace(model=model, state={"messages":[restore]})
        dispatch = Mock()
        with patch.dict(g, {"read_status":Mock(return_value=sample), "request_lamp":dispatch}):
            self.assertIn("没有可恢复", self.route(request).result[0].content)
            dispatch.assert_not_called()
            opened = AIMessage(content="模拟回执", additional_kwargs={"office_lamp_restore_ref":"open"})
            request.state["messages"] = [opened,restore]
            self.route(request)
            dispatch.assert_called_once_with(request, policy, "restore", [opened], restore.content,
                                             recheck_open=False, room_named=None, user_text=restore.content)
            self.assertEqual(model.invoke.call_count, 2)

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
            dict(label="窗帘1", product_type=6, online=True, state={"position_percent": 10, "target_position_percent": 10, "travel_calibrated": True}),
            dict(label="开关面板3", product_type=13, online=True, state={"channel_power": {"2": False}}),
            dict(label="双路继电器1", product_type=7, online=True, state={"channel_power": {"1": True}}),
        ]
        snapshot = dict(observed_at="2026-01-01T00:00:00+00:00", devices=devices)
        self.enterContext(patch.object(module, "read_status", return_value=snapshot))
        lamp = self.enterContext(patch.object(module, "request_lamp", return_value=module.chat_reply("lamp")))
        curtain = self.enterContext(patch.object(module, "move_curtain", return_value=module.chat_reply("curtain")))
        channel = self.enterContext(patch.object(module, "channel_advice", return_value="channel"))
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        policy = dict(actor="test-user", thread="test-thread", room_advice=True, web_score_key_file="fixture", curtain_positions=[35])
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
                    model.invoke.return_value = AIMessage(content=json.dumps(dict(
                        model="home-decision-9b", mode="advice", observed_at=snapshot["observed_at"],
                        target=selected, action=action, inference_ms=3, executed=False, act_now=(utterance==text),
                        value=35, channel=(1 if target=="双路继电器1" else 2))))
                    req = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=utterance, id="r1")]})
                    result = module.route(req)
                    self.assertEqual(model.invoke.call_args.args[0][-1].content, utterance)
                    self.assertEqual(handler.called, accepted)
                    self.assertEqual(sum(h.call_count for h in (lamp, curtain, channel)), int(accepted))
                    if not accepted:
                        self.assertTrue(result.result[0].content)
                        self.assertNotIn("网关已确认", result.result[0].content)

        self.binding.write_text(json.dumps({**policy, "room_named_lamp_control": True}))
        utterance = "请把台灯点亮"
        request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=utterance, id="lamp")]})
        model.invoke.return_value = AIMessage(content=json.dumps(dict(
            model="home-decision-9b", mode="advice", observed_at=snapshot["observed_at"],
            target="灯1", action="turn_on", inference_ms=3, executed=False, act_now=True)))
        for power, extra, expected in [(False, [], True), (True, [], False), (None, [], False),
                                       (False, [{**devices[0], "label": "灯2"}], False)]:
            rows = [{**devices[0], "state": {"power": power}}, *devices[1:], *extra]
            with self.subTest(power=power, duplicate=bool(extra)), patch.object(
                module, "read_status", return_value={**snapshot, "devices": rows}
            ):
                lamp.reset_mock()
                module.route(request)
                self.assertEqual(model.invoke.call_args.args[0][-1].content, utterance)
                self.assertEqual(lamp.called, expected)

    def test_reloaded_scored_and_legacy_readbacks_keep_the_open_turn_for_restore(self):
        from langchain_core.messages import AIMessage, HumanMessage

        find_ref = self.route.__globals__["last_restore_ref"]
        receipt = dict(status="applied", executed=True, power_after=True, restore_ref="opened", environment="office")
        label = "办公室演示灯 · 网关已读回开启"
        prefix = "本次网关读数为关。DGX 动作 turn_on，推理 233 毫秒。"
        for header in (label, prefix + label, prefix + label + "，开灯指令已有网关确认"):
            text = header + "\n\n" + json.dumps(receipt)
            self.assertEqual(find_ref([AIMessage(content=text)]), "opened")
            self.assertIsNone(find_ref([HumanMessage(content=text)]))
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
            def field():
                last = request.state["messages"][-1]
                policy = json.loads(self.binding.read_bytes())
                return module.request_lamp(request, policy, last.id, [], last.content, user_text=last.content)
            with patch.object(module, "runtime_config", self.route.__globals__["runtime_config"]), patch.object(
                module, "read_status", return_value={"online": True, "power": False}
            ) as read:
                reply = field().result[0].content
                self.assertIn("turn_on", reply)
                self.assertIn("本条指令未发送到办公室", reply)
                read.assert_called_once()
                frame, original = model.invoke.call_args.args[0]
                self.assertEqual(original.content, text)
                self.assertEqual(json.loads(frame.content.split("\n", 1)[1]), {"online": True, "power": False})
                model.invoke.return_value = AIMessage(content=json.dumps({**advice, "power_before": True}))
                self.assertIn("未取得可核对", field().result[0].content)
                named = "走廊灯7"
                request.state["messages"] = [HumanMessage(content="打开" + named, id="named-turn")]
                model.invoke.return_value = AIMessage(content=json.dumps({**advice, "lamp_name": named}))
                read.return_value = {"name": named, "online": True, "power": False, "bound": False}
                with patch.object(module.http.client, "HTTPConnection") as transport:
                    reply = field().result[0].content
                    self.assertIn("执行器未绑定这盏灯", reply)
                    transport.return_value.connect.assert_not_called()
                frame, original = model.invoke.call_args.args[0]
                self.assertEqual(original.content, "打开" + named)
                self.assertEqual(json.loads(frame.content.split("\n", 1)[1])["lamp_name"], named)
                read.return_value["bound"] = True
                self.assertIn("本条指令未发送到办公室", field().result[0].content)
                source = "  请点亮走廊灯7。  "
                wire = "打开走廊灯7"
                policy = json.loads(self.binding.read_bytes())
                with patch.object(module.http.client, "HTTPConnection") as transport:
                    transport.return_value.getresponse.return_value.status = 403
                    module.request_lamp(request, policy, "named-turn", [], wire, user_text=source)
                    method, path, raw, _headers = transport.return_value.request.call_args.args
                self.assertEqual((method, path), ("POST", "/named-lamp-turn"))
                body = json.loads(raw)
                self.assertEqual(model.invoke.call_args.args[0][-1].content, source)
                self.assertEqual((body["user_text"], body["text"]), (source, wire))
                signed = sys.modules[spec.name + ".lamp_score_receipt"]
                ctx = signed.lamp_context(policy["actor"], policy["thread"], "named-turn", wire, user_text=source)
                self.assertEqual(signed.verify_named(key, body["advice"], ctx, named)["model_action"], "turn_on")
                with self.assertRaises(ValueError):
                    signed.verify_named(key, body["advice"], signed.lamp_context(
                        policy["actor"], policy["thread"], "named-turn", wire), named)

    def test_curtain_rejects_preview_stale_or_executed_model_results(self):
        from langchain_core.messages import AIMessage, HumanMessage
        from unittest.mock import Mock

        self.binding.write_text(json.dumps(dict(actor="test-user", thread="test-thread", room_advice=True,
                                               curtain_control=True, curtain_positions=[5])))
        snapshot = dict(observed_at="2026-12-08T01:01:00Z", devices=[
            dict(label="窗帘1", product_type=6, online=True,
                 state=dict(position_percent=0, target_position_percent=0, travel_calibrated=True))])
        text = "这幅窗帘请调到 5%"
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id="curtain")]})
        result = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=8,
                      observed_at=snapshot["observed_at"], target="窗帘1", action="position", value=5, act_now=True)
        dispatch = Mock()
        with patch.dict(self.route.__globals__, {"move_curtain": dispatch, "read_status": Mock(return_value=snapshot)}):
            for changed in (dict(mode="preview"), dict(observed_at="2026-12-08T00:00:00Z"), dict(executed=True)):
                with self.subTest(changed=changed):
                    model.invoke.return_value = AIMessage(content=json.dumps({**result, **changed}))
                    self.assertIn("未能核实", self.route(request).result[0].content)
                    self.assertEqual(model.invoke.call_args.args[0][-1].content, text)
                    dispatch.assert_not_called()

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
                self.assertIn("模拟设备 · 网关已读回开启，开灯指令已有网关确认", self.turn(server.server_port))
                for response in (
                    {**good, "gateway_ack": False, "executed": None},
                    {**good, "gateway_ack": False},
                    {k: v for k, v in good.items() if k != "gateway_ack"},
                ):
                    text, payload = self.turn(server.server_port).split("\n\n")
                    self.assertIn("网关已读回开启，开灯指令未获网关确认", text)
                    self.assertIsNone(json.loads(payload)["executed"])
                response = dict(environment="fixture", status="observation_failed", executed=False)
                self.assertIn("未取得目标灯的有效读数", self.turn(server.server_port))
                response["prior_lamp_trial_pending"] = True
                self.assertIn("旧操作待核对", self.turn(server.server_port))
                response["executed"] = None
                self.assertIn("执行结果待核对", self.turn(server.server_port))
                from langchain_core.messages import AIMessage, HumanMessage

                opened = AIMessage(content="", additional_kwargs={"office_lamp_restore_ref": "open"})
                undo = HumanMessage(content="恢复办公室演示灯", id="undo")
                restore = SimpleNamespace(state={"messages": [opened, undo]})
                response = dict(environment="fixture", status="pending_reconciliation", executed=None,
                                restore_confirmation_expired=True)
                self.assertIn("发出恢复指令前停止", self.route(restore).result[0].content)
                self.assertEqual(requests[-1]["restore_for"], "open")
                response["gateway_ack"] = True
                self.assertIn("执行结果待核对", self.route(restore).result[0].content)
                self.assertEqual(len(requests), 17)
            finally:
                server.shutdown()
                worker.join()

    def test_curtain_control_sends_original_turn_and_requires_current_position(self):
        from langchain_core.messages import AIMessage, HumanMessage
        from unittest.mock import Mock

        received = []

        class Field(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                body = dict(
                    environment="fixture",
                    status="position_observed",
                    message=received[-1][1]["message"],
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
                key = self.binding.with_name("curtain.key")
                key.write_bytes(b"local-test-key-material-for-curtain-scores")
                digest = "a" * 64
                self.binding.write_text(
                    json.dumps(
                        dict(
                            actor="test-user",
                            thread="test-thread",
                            host="127.0.0.1",
                            port=server.server_port,
                            service_key="synthetic",
                            room_advice=True,
                            curtain_control=True,
                            curtain_positions=[0, 5],
                            curtain_web_score_key_file=str(key),
                            curtain_policy_sha256=digest,
                        )
                    )
                )
                text = "让这幅窗帘留条缝，位置调到 5% 就行。"
                sample = dict(observed_at="2026-12-08T01:00:00Z", devices=[
                    dict(label="窗帘1", product_type=6, online=True,
                         state=dict(position_percent=0, target_position_percent=0, travel_calibrated=True))])
                decision = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=11,
                                observed_at=sample["observed_at"], target="窗帘1", action="position", value=5, act_now=True)
                model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
                model.invoke.return_value = AIMessage(content=json.dumps(decision))
                with patch.dict(self.route.__globals__, {"read_status": Mock(return_value=sample)}):
                    for turn, expected in (("m1", "待核对"), ("m2", "网关读回当前位置 5%")):
                        request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id=turn)]})
                        self.assertIn(expected, self.route(request).result[0].content)
                        self.assertEqual(model.invoke.call_args.args[0][-1].content, text)
                self.assertEqual(model.invoke.call_count, 2)
                from office_middleware_test.lamp_score_receipt import curtain_context, verify_curtain

                for turn, (path, body) in zip(("m1", "m2"), received, strict=True):
                    wire = "把办公室窗帘调到5%"
                    self.assertEqual((path, body["text"], body["message"]), ("/curtain-turn", wire, turn))
                    ctx = curtain_context("test-user", "test-thread", turn, wire, digest)
                    advice = verify_curtain(key, body["advice"], ctx)
                    self.assertEqual((advice["position_before"], advice["proposed_position"]), (0, 5))
                    with self.assertRaises(ValueError):
                        verify_curtain(key, {**advice, "proposed_position": 50}, ctx)
            finally:
                server.shutdown()
                worker.join()

    def test_channel_command_keeps_target_and_checks_model_against_readback(self):
        from unittest.mock import Mock

        from langchain_core.messages import AIMessage, HumanMessage

        text = "闭合办公室开关面板3第2路触点"
        self.binding.write_text(json.dumps({"actor": "test-user", "thread": "test-thread"}), encoding="utf-8")
        model = SimpleNamespace(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1",
                                invoke=Mock())
        req = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id="channel-test")]})
        observed = dict(device_kind="panel_channel", device_index=3, channel=2, online=True, contact_closed=False)
        valid = dict(**observed, mode="advice", model="home-decision-9b", executed=False,
                     inference_ms=234, model_action="close_contact")
        functions = self.route.__globals__
        def advice():
            return functions["channel_advice"](req, json.loads(self.binding.read_bytes()), text,
                                               functions["CHANNEL_COMMAND"].fullmatch(text), "channel-test", user_text=text)
        with patch.dict(functions, {"read_status": Mock(return_value=False)}):
            model.invoke.return_value = AIMessage(content=json.dumps(valid))
            result = advice()
            self.assertIn("DGX 建议闭合", result)
            self.assertIn("未向网关发令", result)
            frame, original = model.invoke.call_args.args[0]
            self.assertEqual(original.content, text)
            self.assertEqual(json.loads(frame.content.split("\n", 1)[1]), observed)
            functions["read_status"].assert_called_once_with(
                {"actor": "test-user", "thread": "test-thread"}, all_devices=True, channel=("开关面板3", "2")
            )
            for mismatch in ({"channel": 1}, {"device_index": False}, {"contact_closed": True}):
                model.invoke.return_value = AIMessage(content=json.dumps({**valid, **mismatch}))
                self.assertIn("未取得", advice())
            model.invoke.return_value = AIMessage(content=json.dumps({**valid, "model_action": "open_contact"}))
            self.assertIn("不一致", advice())
        with patch.dict(functions, {"read_status": Mock(return_value="没有返回本通道") }):
            model.invoke.reset_mock()
            self.assertEqual(advice(), "没有返回本通道")
            model.invoke.assert_not_called()
            model.invoke.return_value = AIMessage(content=json.dumps(valid))
            call = functions["channel_advice"](
                req, {"actor": "test-user", "thread": "test-thread"}, text,
                functions["CHANNEL_COMMAND"].fullmatch(text), "channel-test", closed=False,
            )
            self.assertIn("DGX 建议闭合", call)
            functions["read_status"].assert_called_once()
            self.assertEqual(model.invoke.call_args.args[0][-1].content, text)
        for invalid in ("不要" + text, text + "以及其他路", "闭合办公室开关面板3全部触点"):
            self.assertIsNone(functions["CHANNEL_COMMAND"].fullmatch(invalid))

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
        scores = importlib.import_module(spec.name + ".lamp_score_receipt")
        key = self.binding.with_suffix(".key")
        key.write_bytes(b"private-synthetic-channel-key" * 2)
        digest = "a" * 64
        text = "闭合办公室开关面板3第2路触点"
        model = SimpleNamespace(
            model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1", invoke=Mock()
        )
        req = SimpleNamespace(
            model=model, state={"messages": [HumanMessage(content=text, id="test-channel-message")]}
        )
        advice = dict(
            mode="advice",
            model="home-decision-9b",
            online=True,
            executed=False,
            contact_closed=False,
            model_action="close_contact",
            device_kind="panel_channel",
            device_index=3,
            channel=2,
            inference_ms=247,
        )
        model.invoke.return_value = AIMessage(content=json.dumps(advice))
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
                    patch.object(module, "read_status", return_value=False),
                ):
                    def send():
                        return module.channel_advice(req, json.loads(self.binding.read_bytes()), text,
                                                     module.CHANNEL_COMMAND.fullmatch(text), "test-channel-message", user_text=text)
                    self.assertIn("网关已确认本条指令", send())
                    self.assertIn("尚未取得可核对", send())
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
                    snapshot = json.loads(messages[0].content.split("\n", 1)[1])
                    state = snapshot["devices"][0]["state"]
                    self.assertEqual(state, {"backlight_on": True} if modes["/room-property-observation"] == 200 else {})
                    action = "backlight_off" if state.get("backlight_on") else "clarify"
                    return AIMessage(content=json.dumps(dict(model="home-decision-9b", mode="advice", executed=False,
                        observed_at=snapshot["observed_at"], target=row["label"], action=action, act_now=True, inference_ms=2)))
                model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
                model.invoke.side_effect = decide
                request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id="indicator")]})
                writer = Mock()
                with patch.dict(self.route.__globals__, {"request_property": writer}):
                    for code, expected, paths in [
                        (200, "尚未登记", ["/room-property-observation"]),
                        (404, "请说明", ["/room-property-observation", "/room-observation"]),
                        (403, "读取授权", ["/room-property-observation"]),
                    ]:
                        requests.clear()
                        modes["/room-property-observation"] = code
                        with self.subTest(status=code):
                            self.assertIn(expected, self.route(request).result[0].content)
                            self.assertEqual(requests, paths)
                            writer.assert_not_called()
                    self.assertEqual(model.invoke.call_count, 2)
            finally:
                server.shutdown()
                worker.join()

    def test_backlight_query_reads_again_after_model_selects_the_panel(self):
        from langchain_core.messages import AIMessage
        from unittest.mock import Mock

        functions = self.route.__globals__
        panel = dict(label="开关面板3", product_type=13, online=True, state={"channel_power": {"1": True}})
        snap = {"devices": [panel], "observed_at": "2026-12-01T10:00:00+00:00"}
        selected = dict(mode="advice", model="home-decision-9b", target=panel["label"],
                        action="read_backlight", observed_at=snap["observed_at"], inference_ms=12, executed=False)
        model = SimpleNamespace(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1",
                                invoke=Mock(return_value=AIMessage(content=json.dumps(selected))))
        request = SimpleNamespace(model=model)
        query = ("backlight", panel["label"], None, "read_backlight")
        text = "查看开关面板3的背光状态"
        for state, expected in (({"backlight_on": False}, "背光已关闭"), ({"backlight_on": True}, "背光已开启"),
                                ({"channel_power": {"1": True}}, "尚无有效"), ({"backlight_on": 1}, "尚无有效")):
            answer = functions["device_readback"]([{**panel, "state": state}], query, "12:00:00")
            with patch.dict(functions, {"read_status": Mock(side_effect=[snap, answer])}):
                result = functions["route_room"](request, {}, text, "test-query", [])
                self.assertIn(expected, result.result[0].content)
                functions["read_status"].assert_called_with({}, all_devices=True, query=query)
                self.assertEqual(model.invoke.call_args.args[0][-1].content, text)

    def test_scored_query_reads_only_matching_device_and_requested_property(self):
        from langchain_core.messages import AIMessage, HumanMessage
        from unittest.mock import Mock

        self.binding.write_text(json.dumps(dict(actor="test-user", thread="test-thread", room_advice=True)))
        sensor = dict(label="移动照度传感器1", product_type=138, online=True,
                      state={"illuminance_lux": 0, "motion_detected": False})
        panel = dict(label="开关面板2", product_type=13, online=True, state={"channel_power": {"1": True, "2": False}})
        snap = dict(observed_at="2026-12-08T01:10:00Z", devices=[sensor, panel])
        model = Mock(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1")
        cases = [
            ("这儿实际有多亮？", sensor, "read_lux", {}, "照度 0 lx"),
            ("这边有人动过吗？", sensor, "read_motion", {}, "未检测到移动"),
            ("面板二的第二路现在通着吗？", panel, "read", {"channel": 2}, "第 2 路的开关读数为关"),
            ("还有第三路吗？", panel, "read", {"channel": 3}, "没有返回"),
            ("你说哪一路？", panel, "clarify", {}, "请说明"),
        ]
        def reply(text, row, action, extra):
            request = SimpleNamespace(model=model, state={"messages": [HumanMessage(content=text, id="query")]})
            model.invoke.return_value = AIMessage(content=json.dumps(dict(
                mode="advice", model="home-decision-9b", executed=False, inference_ms=3,
                target=row["label"], action=action, observed_at=snap["observed_at"], **extra)))
            response = self.route(request).result[0].content
            frame, raw = model.invoke.call_args.args[0]
            self.assertEqual(raw.content, text)
            self.assertEqual(json.loads(frame.content.split("\n", 1)[1])["devices"], snap["devices"])
            return response

        with patch.dict(self.route.__globals__, {"read_status": Mock(return_value=snap)}):
            for text, row, action, extra, expected in cases:
                with self.subTest(action=action, text=text):
                    self.assertIn(expected, reply(text, row, action, extra))
            sensor["state"] = {"illuminance_lux": -1, "motion_detected": 1}
            self.assertIn("尚无有效", reply(cases[0][0], sensor, "read_lux", {}))
            self.assertIn("尚无有效", reply(cases[1][0], sensor, "read_motion", {}))
            snap["devices"].append(panel)
            self.assertIn("未能核实", reply(cases[2][0], panel, "read", {"channel": 2}))


if __name__ == "__main__":
    unittest.main()
