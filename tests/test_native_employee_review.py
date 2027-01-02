"""Trial regression in the deployed MossWork Python environment, with no device transport."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("moss_harness"), "requires the MossWork runtime")
class NativeReviewTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
        spec = importlib.util.spec_from_file_location("employee_test", source, submodule_search_locations=[str(source.parent)])
        module = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name: module}))
        spec.loader.exec_module(module)
        self.m = module
        self.native = importlib.import_module("employee_test.native_review")
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = self.folder / "binding.json"
        self.enterContext(patch.dict(os.environ, {"MOSSWORK_LAMP_BINDING": str(self.file)}))
        key = self.folder / "score.key"
        key.write_bytes(b"test-only-score" * 4)
        self.policy = dict(actor="a", thread="t", room_lamp_control=True, web_score_key_file=str(key),
                           scene_booking={"mentor_model": "test"})
        self.file.write_text(json.dumps(self.policy))
        self.gate = dict(binding=hashlib.sha256(self.native.encode(self.policy)).hexdigest(), lamp="壁灯",
                         nonce="a" * 32, until=int(time.time()) + 240, mode="preview")
        self.marker = self.folder / "office-native-review.json"
        self.names = ("壁灯", "吊灯", "台灯", "射灯")
        self.before = dict(absolute_lamp_power=True, observed_at=(datetime.now(timezone.utc)-timedelta(seconds=4)).isoformat(),
                           lamp_bindings={k: {"bound":True, "target_handle":"c"*64} for k in self.names},
                           devices=[dict(label="l"+str(i), display_name=n, product_type=3, online=True,
                                         state=dict(power=False, brightness_percent=70, color_temperature_kelvin=3000))
                                    for i,n in enumerate(self.names)])
        self.after = deepcopy(self.before)
        self.after["observed_at"] = datetime.now(timezone.utc).isoformat()
        self.result = dict(target="l0", action="turn_on", model="home-decision-9b", mode="advice",
                           executed=False, observed_at=self.before["observed_at"])
        self.request = NS(model=NS(model_name="home-decision-9b", openai_api_base="http://127.0.0.1:18769/v1"))
        self.text = "请点亮壁灯，吊灯维持原样"
        self.edits = {}
        self.named_votes = {}
        self.post = self.enterContext(patch.object(self.native, "post", side_effect=self.answer))
        self.dispatch = self.enterContext(patch.object(self.m, "room_power_turn", return_value="dispatch"))
        named = dict(name="壁灯", power=False, bound=True, target_handle="c"*64)
        self.enterContext(patch.object(self.m, "absolute_binding", return_value=("identity", named)))
        self.fresh = self.result | dict(observed_at=self.after["observed_at"], inference_ms=20)
        self.score = self.enterContext(patch.object(self.m, "score_room", return_value=self.fresh))
        self.enterContext(patch.object(self.m, "read_status", return_value=self.after))

    def answer(self, model, ctx, policy, body):
        data = json.loads(body)
        self.assertEqual(data["text"], self.text)
        self.assertEqual(set(data), {"text","schema","lamps","request_id","observed_at"})
        step = {"设备":"壁灯", "动作":"on", "值":None}
        evidence = {"实物写入":False, "云端调用":False, "路径":"本地 9B → 本地 30B 对照",
                    "计划":{"步骤":[step], "保持原状":["吊灯"]}, "9B":{"候选":None, "动作":"clarify"}}
        evidence["9B"].update(self.named_votes)
        result = {k:data[k] for k in ("schema","request_id","observed_at")}
        return result | dict(evidence=evidence, review={"target":"壁灯","power":True},
                             binding=hashlib.sha256(body).hexdigest(), executed=False, elapsed_ms=128) | self.edits

    def invoke(self):
        return self.m.native_review_turn(self.request, NS(), self.policy, self.text, "msg", [],
                                         self.before, self.result, {}, {})

    def enable(self, **kwargs):
        self.marker.write_text(json.dumps(self.gate | kwargs))

    def scope(self, targets, mode="preview"):
        record = {k:v for k,v in self.gate.items() if k != "lamp"}
        self.marker.write_bytes(self.native.encode(record | dict(targets=targets, mode=mode)))

    def test_scope_can_hold_four_lamps_but_the_models_do_not_see_the_allowlist(self):
        names = list(self.names)
        targets = {n: dict(identity=str(i+1)*64, powers=[True, False]) for i,n in enumerate(names)}
        self.scope(targets, "supervised")
        self.m.absolute_binding.return_value = ("1"*64, {})
        self.assertEqual(self.invoke(), "dispatch")
        self.assertEqual(self.dispatch.call_args.kwargs["reviewed_identity"], "1"*64)
        body = json.loads(self.post.call_args.args[-1])
        self.assertEqual(set(body), {"text", "schema", "request_id", "observed_at", "lamps"})
        self.assertEqual(set(body["lamps"]), set(names))
        self.dispatch.assert_called_once()
        self.score.assert_called_once()

    def test_scope_cannot_substitute_target_direction_or_identity(self):
        self.m.absolute_binding.return_value = ("1"*64, {})
        for allowed in ({"吊灯":dict(identity="1"*64, powers=[True])},
                        {"壁灯":dict(identity="1"*64, powers=[False])},
                        {"壁灯":dict(identity="2"*64, powers=[True])}):
            self.scope(allowed, "supervised")
            self.assertIn("未发送", self.invoke().result[0].content)
        self.enable(lamp="吊灯", mode="supervised")
        self.assertIn("未发送", self.invoke().result[0].content)
        self.dispatch.assert_not_called()
        self.score.assert_not_called()

    def test_scope_rejects_unpinned_conflicting_or_malformed_targets_before_scoring(self):
        valid = dict(identity="1"*64, powers=[True])
        for invalid in ({}, [], {"壁灯":True}, {"灯":valid," 灯":valid},
                        {"灯":valid, "吊灯":valid},
                        {str(n):dict(identity=str(n)*64,powers=[True]) for n in range(5)},
                        *({"壁灯":valid | {"powers":p}} for p in ([], [1], [False,False], [None], "all")),
                        {"壁灯":valid | {"identity":None}},
                        {"壁灯":valid | {"extra":True}}):
            self.scope(invalid, "supervised")
            self.assertIn("未发送", self.invoke().result[0].content)
        self.enable(targets={"壁灯":valid},mode="supervised")
        self.assertIn("未发送", self.invoke().result[0].content)
        self.post.assert_not_called()
        self.dispatch.assert_not_called()

    def test_disallow_identity_change_during_final_validation(self):
        self.scope({"壁灯":dict(identity="primary:"+"b"*64, powers=[True])})
        self.m.absolute_binding.side_effect = [("primary:"+"b"*64, {}), ("primary:"+"d"*64, {})]
        self.assertIn("未发送", self.invoke().result[0].content)
        self.score.assert_called_once()
        self.dispatch.assert_not_called()

    def single_target(self):
        self.text = "开壁灯"
        self.result["inference_ms"] = 11
        self.scope({"壁灯":dict(identity="1"*64, powers=[True])}, "supervised")
        self.m.absolute_binding.return_value = ("1"*64, {})

    def independent(self, model, context, policy, body):
        data = json.loads(body)
        self.assertEqual(set(data), {"schema","request_id","text","observed_at","lamps","review_only"})
        self.assertIs(data["review_only"], True)
        self.assertEqual(data["text"], self.text)
        answer = {k:data[k] for k in ("schema","request_id","observed_at")}
        return answer | dict(binding=hashlib.sha256(body).hexdigest(), executed=False, elapsed_ms=30,
                             evidence={"source":"independent_review"}, review={"target":"壁灯","power":True}) | self.edits

    def test_exact_room_target_and_blind_agreement_still_need_a_fresh_confirmation(self):
        self.single_target()
        self.post.side_effect = self.independent
        self.assertEqual(self.invoke(), "dispatch")
        self.post.assert_called_once()
        self.score.assert_called_once_with(self.request, self.after, self.text)
        self.assertIs(self.dispatch.call_args.args[7], self.fresh)
        self.assertEqual(self.dispatch.call_args.args[9]["native_reused_room"], 1)
        self.fresh["target"] = "l1"
        self.assertIn("没有发送", self.invoke().result[0].content)
        self.dispatch.assert_called_once()

    def setup_daily(self, mode="review"):
        self.text = "开壁灯"
        self.result["inference_ms"] = 11
        self.profile = self.folder / self.native.DAILY_FILE
        targets = {n: dict(identity=str(i + 1) * 64, powers=[True, False]) for i, n in enumerate(self.names)}
        for snapshot in (self.before, self.after):
            for name, pin in targets.items():
                snapshot["lamp_bindings"][name]["target_handle"] = pin["identity"]
        self.daily = dict(schema=self.native.DAILY_SCHEMA, binding=self.gate["binding"], mode=mode,
                          nonce="b"*32, targets=targets)
        self.profile.write_bytes(self.native.encode(self.daily))
        self.m.absolute_binding.return_value = ("1"*64, dict(name="壁灯", power=False, target_handle="1"*64))
        self.baseline = self.enterContext(patch.object(self.m, "_baseline_enabled", return_value=True))
        self.post.side_effect = self.independent

    def regular(self):
        return self.m.native_review_turn(self.request, NS(), self.policy, self.text, "msg", [],
                                         self.before, self.result, {}, {}, daily=True)

    def test_daily_only_runs_after_the_regular_device_route_has_selected_a_named_turn(self):
        self.setup_daily()
        self.assertIsNone(self.invoke())
        self.post.assert_not_called()
        self.assertEqual(self.regular(), "dispatch")
        self.dispatch.assert_called_once()
        self.assertEqual(self.dispatch.call_args.kwargs["reviewed_identity"], "1"*64)
        self.score.assert_called_once_with(self.request, self.after, self.text)
        self.text = "打开演示灯"
        self.assertIsNone(self.regular())
        self.profile.unlink()
        self.text = "开壁灯"
        self.assertIsNone(self.regular())
        self.post.assert_called_once()
        self.dispatch.assert_called_once()

    def test_daily_second_score_reuses_the_validated_schema_but_not_the_reading(self):
        self.setup_daily()
        self.result["room_model_format"] = "lamp_goals"
        self.fresh["room_model_format"] = "lamp_goals"
        self.assertEqual(self.regular(), "dispatch")
        self.score.assert_called_once_with(self.request, self.after, self.text, reviewed_format="lamp_goals")
        for fmt in ("v4", None, "scenes/lamp_goals"):
            self.fresh["room_model_format"] = fmt
            self.assertIn("没有发送", self.regular().result[0].content)
        self.dispatch.assert_called_once()

    def test_daily_preview_never_dispatches(self):
        self.setup_daily("preview")
        self.assertIn("彩排通过", self.regular().result[0].content)
        self.score.assert_called_once()
        for snapshot in (self.before, self.after):
            snapshot["lamp_bindings"]["壁灯"]["target_handle"] = "c"*64
        self.assertIn("未发送", self.regular().result[0].content)
        self.dispatch.assert_not_called()

    def test_daily_is_not_a_trial_extension_or_a_grant(self):
        self.setup_daily()
        for change in (dict(mode="supervised"), dict(until=1), dict(binding="c"*64), dict(schema="other"),
                       dict(targets={}), dict(nonce=None), dict(grant_mode="repeatable")):
            self.profile.write_bytes(self.native.encode(self.daily | change))
            self.assertIn("未发送", self.regular().result[0].content)
        self.profile.write_bytes(self.native.encode(self.daily))
        self.enable(mode="supervised")
        self.assertIn("未发送", self.regular().result[0].content)
        self.assertIn("未发送", self.invoke().result[0].content)
        self.marker.unlink()
        self.baseline.return_value = False
        self.assertIn("未发送", self.regular().result[0].content)
        self.baseline.return_value = True
        self.policy["room_lamp_control"] = False
        self.assertIn("未发送", self.regular().result[0].content)
        self.post.assert_not_called()
        self.dispatch.assert_not_called()

    def test_daily_requires_a_full_room_decision_before_and_after_the_review(self):
        self.setup_daily()
        for change in (dict(action="clarify"), dict(target="l1"), dict(action="run_scene"),
                       dict(request_purpose="rule"), dict(members=[]), dict(observed_at="yesterday")):
            with patch.dict(self.result, change):
                self.assertIsNotNone(self.regular())
        self.post.assert_not_called()
        for change in (dict(request_purpose="rule"), dict(action="turn_off"), dict(target="l1")):
            with patch.dict(self.fresh, change):
                self.assertIsNotNone(self.regular())
        self.m.absolute_binding.return_value = ("2"*64, {})
        self.assertIsNotNone(self.regular())
        self.dispatch.assert_not_called()

    def test_daily_stops_on_failure_or_revocation_in_flight_without_fallthrough(self):
        self.setup_daily()
        self.post.side_effect = TimeoutError()
        self.assertIsNotNone(self.regular())
        self.post.side_effect = self.independent
        self.edits = {"review": None}
        self.assertIsNotNone(self.regular())
        self.score.assert_not_called()
        self.edits = {}
        def revoked(*args):
            self.profile.unlink()
            return self.fresh
        self.score.side_effect = revoked
        self.assertIn("没有发送", self.regular().result[0].content)
        self.dispatch.assert_not_called()

    def test_daily_routing_mixed_employee_turns(self):
        from employee_test import lamp_review
        self.setup_daily()
        m = self.m
        for obj, attr, value in (
            (lamp_review, "lookup", None), (m, "first_room_read", (self.before, None)),
            (m, "current_room_history", ({}, None)), (m, "room_capability_context", {}),
            (m, "_score_options", {}), (m, "_schedule_identity", None),
            (m.office_booking, "after_room_score", None),
        ):
            self.enterContext(patch.object(obj, attr, return_value=value))
        legacy = self.enterContext(patch.object(m, "room_inventory_reply", return_value="inventory"))
        def run(result, text=None, message="user"):
            with patch.object(m, "score_initial_room", return_value=self.result | result):
                return m._route_room(self.request, self.policy, text or self.text, message, [], True, {}, {},
                                     time.perf_counter(), NS())
        self.assertEqual(run(dict(action="list_devices", target="room"), "现在有哪些设备"), "inventory")
        legacy.assert_called_once()
        self.post.assert_not_called()
        # Room says keep while the independent goal is on and the sensor says off.
        note = run(dict(action="keep")).result[0].content
        self.assertIn("未能核实", note)
        self.assertNotIn("当前关闭", note)
        self.post.assert_called_once()
        self.dispatch.assert_not_called()
        self.post.reset_mock()
        self.assertEqual(run({}), "dispatch")
        self.post.assert_called_once()
        self.edits = {"review": None}
        self.assertIn("未通过", run({}).result[0].content)
        self.dispatch.assert_called_once()
        self.assertEqual(run({}, message="cron:emulated"), "dispatch")
        self.assertNotIn("reviewed_identity", self.dispatch.call_args.kwargs)
        self.assertEqual(self.post.call_count, 2)

    def test_decline_uses_only_an_exact_span_and_checks_the_room_aliases(self):
        self.setup_daily()
        self.text = "请开壁灯和排风机"
        reason = dict(source="independent_review", reason="additional_device", span=[5, 8])
        self.edits = dict(review=None, evidence=reason)
        self.assertIn("没有匹配到「排风机」", self.regular().result[0].content)
        self.before["devices"].append(dict(label="换气设备1", display_name="排风机1", product_type=7, online=True))
        self.assertIn("多台设备", self.regular().result[0].content)
        for span in (None, [], [5, 9], [-1, 1], [True, 3], [2, 2], [2, 3]):
            self.edits = dict(review=None, evidence=reason | {"span":span})
            self.assertIn("未发送", self.regular().result[0].content)
        self.edits = dict(evidence=reason)
        self.assertIn("未发送", self.regular().result[0].content)
        self.edits = dict(review=None, evidence=dict(source="independent_review", reason="unknown_location"))
        self.assertIn("位置", self.regular().result[0].content)
        self.edits["binding"] = "stale"
        self.assertNotIn("位置", self.regular().result[0].content)
        self.score.assert_not_called()
        self.dispatch.assert_not_called()

    def room_without_writes(self):
        from employee_test import lamp_review
        self.policy.update(room_batch_control=True, room_named_lamp_control=True)
        self.file.write_text(json.dumps(self.policy))
        self.gate["binding"] = hashlib.sha256(self.native.encode(self.policy)).hexdigest()
        self.setup_daily()
        m = self.m
        for obj, attr, value in (
            (m, "first_room_read", (self.before, None)), (m, "current_room_history", ({}, None)),
            (m, "room_capability_context", {}), (m, "_score_options", {}), (m, "_schedule_identity", None),
            (m.office_booking, "after_room_score", None), (lamp_review, "interactive", False),
        ):
            self.enterContext(patch.object(obj, attr, return_value=value))
        lookup = self.enterContext(patch.object(lamp_review, "lookup", return_value=None))
        def run(result, message="user"):
            with patch.object(m, "score_initial_room", return_value=self.result | result):
                return m._route_room(self.request, self.policy, self.text, message, [], True, {}, {},
                                     time.perf_counter(), NS()).result[0].content
        return run, lookup

    def test_keep_only_reports_the_matching_room_lamp_and_verified_power(self):
        run, lookup = self.room_without_writes()
        keep = dict(action="keep")
        self.text = "关闭隔壁那间的壁灯"
        self.edits = dict(review=None, evidence=dict(source="independent_review", reason="unknown_location"))
        note = run(keep)
        self.assertIn("位置", note)
        self.assertNotIn("当前关闭", note)
        self.text = "请把壁灯关了吧"
        self.edits = dict(review=dict(target="壁灯", power=False))
        self.assertIn("壁灯当前关闭", run(keep))
        self.before["devices"][0]["state"]["power"] = True
        self.text = "打开壁灯"
        self.edits = {}
        self.assertIn("壁灯当前开启", run(keep))
        for edit in (dict(review=None), dict(review=dict(target="壁灯",power=1)),
                     dict(review=dict(target="吊灯",power=True)), dict(review=dict(target="壁灯",power=False)),
                     dict(binding="old"), dict(executed=True), dict(observed_at="old")):
            self.edits = edit
            content = run(keep)
            self.assertIn("没有发送设备指令", content)
            self.assertNotIn("网关读到", content)
        self.post.side_effect = TimeoutError()
        self.assertIn("无法核实", run(keep))
        self.post.reset_mock()
        for text in ("打开吊灯", "两盏都开"):
            self.text = text
            self.assertIn("无法核实", run(keep))
        self.post.assert_not_called()
        self.text = "打开壁灯和吊灯"
        self.assertIn("无法核实", run(keep))
        self.post.assert_called_once()
        self.assertIs(json.loads(self.post.call_args.args[-1])["pair_only"], True)
        self.assertTrue(all("offer" not in call.kwargs for call in lookup.call_args_list))
        self.dispatch.assert_not_called()

    def test_keep_rechecks_profile_after_the_vote(self):
        run, _ = self.room_without_writes()
        self.text = "关闭壁灯"
        self.edits = dict(review=dict(target="壁灯", power=False))
        def removed(*args):
            self.profile.unlink()
            return self.independent(*args)
        self.post.side_effect = removed
        self.assertIn("无法核实", run(dict(action="keep")))
        self.post.assert_called_once()
        self.dispatch.assert_not_called()

    def test_unbooked_hold_reports_no_timer_for_targeted_and_untargeted_results(self):
        run, lookup = self.room_without_writes()
        self.text = "等20秒帮我开射灯"
        for target in (None, "l3"):
            content = run(dict(action="hold", target=target))
            self.assertIn("没有创建预约", content)
            self.assertIn("暂不支持单灯倒计时", content)
        self.text = "先别操作了"
        self.assertNotIn("单灯倒计时", run(dict(action="hold", target=None)))
        self.assertTrue(all("offer" not in call.kwargs for call in lookup.call_args_list))
        self.post.assert_not_called()
        self.dispatch.assert_not_called()

    def test_named_hold_does_not_imply_a_timer(self):
        run, lookup = self.room_without_writes()
        for text in ("射灯先别开", "能不能说说关射灯的步骤", "射灯20秒前是什么状态",
                     "吊灯先不动，壁灯也别调整", "壁灯怎么样，射灯要不要动", "等20秒开射灯和壁灯"):
            self.text = text
            for target in (None, "l3"):
                content = run(dict(action="hold", target=target))
                self.assertNotIn("倒计时", content)
                self.assertIn("没有发送设备指令，也没有创建预约", content)
        for text in ("十秒后打开射灯", "两分钟以后打开壁灯", "等 30 秒再点亮射灯"):
            self.text = text
            self.assertIn("暂不支持单灯倒计时", run(dict(action="hold", target=None)))
        self.policy.pop("scene_booking")
        self.assertNotIn("倒计时", run(dict(action="hold", target=None)))
        self.assertTrue(all("offer" not in call.kwargs for call in lookup.call_args_list))
        self.post.assert_not_called()
        self.dispatch.assert_not_called()

    def test_hold_without_room_observation_reports_read_failure_and_no_booking(self):
        run, _ = self.room_without_writes()
        self.text = "等20秒帮我开射灯"
        self.m.first_room_read.return_value = ("当前灯态未知。", None)
        hold = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=9,
                    purpose="hold", operation="hold")
        with patch.object(self.m, "scoped_advice", return_value=hold):
            note = run({})
        self.assertIn("当前灯态未知", note)
        self.assertIn("没有创建预约", note)
        self.assertNotIn("已收到暂缓", note)
        self.post.assert_not_called()
        self.dispatch.assert_not_called()

    def test_explanation_cannot_resolve_an_abstention_or_offer_a_partial_group(self):
        run, lookup = self.room_without_writes()
        self.text = "打开壁灯和烘干机"
        group = dict(target="group", group="全部壁灯", members=["l0"])
        self.edits = dict(review=None, evidence=dict(source="independent_review", reason="additional_device", span=[5,8]))
        for row in (dict(action="clarify", target=None), dict(action="clarify", target="clarify"), group):
            self.assertIn("没有匹配到「烘干机」", run(row))
        self.assertEqual(self.post.call_count, 3)
        self.edits = {"review":None}
        self.assertIn("只包含一盏灯", run(group))
        self.edits = {}
        self.assertIn("请说明", run(dict(action="clarify", target="clarify")))
        self.assertIn("批量预览", run(group))
        self.post.side_effect = TimeoutError()
        self.assertIn("没有发送", run(group))
        self.assertIn("请说明", run(dict(action="clarify", target="clarify")))
        self.post.reset_mock()
        self.assertIn("请说明", run(dict(action="clarify", target="clarify"), "cron:test"))
        self.text = "请开热水器"
        self.assertIn("请说明", run(dict(action="clarify", target="clarify")))
        self.post.assert_not_called()
        self.assertTrue(all("offer" not in call.kwargs for call in lookup.call_args_list))
        self.dispatch.assert_not_called()
        self.score.assert_not_called()

    def pair_fixture(self, mode="review"):
        from employee_test import lamp_review
        self.policy.update(room_batch_control=True, room_named_lamp_control=True)
        self.file.write_text(json.dumps(self.policy))
        self.gate["binding"] = hashlib.sha256(self.native.encode(self.policy)).hexdigest()
        self.setup_daily(mode)
        self.text = "开壁灯，关吊灯"
        self.goals = {"壁灯":dict(op="on", value=None), "吊灯":dict(op="off", value=None)}
        self.proof = dict(source="independent_pair", goals=self.goals)
        def answer(model, ctx, policy, body):
            data = json.loads(body)
            self.assertEqual(data["text"], self.text)
            self.assertIs(data["pair_only"], True)
            self.assertEqual(set(data), {"schema","text","request_id","observed_at","lamps","pair_only"})
            result = {k:data[k] for k in ("schema","request_id","observed_at")}
            return result | dict(binding=hashlib.sha256(body).hexdigest(), executed=False, elapsed_ms=30,
                                 evidence=self.proof, review=None) | self.edits
        self.post.side_effect = answer
        m = self.m
        for obj, attr, value in (
            (m, "first_room_read", (self.before, None)), (m, "current_room_history", ({}, None)),
            (m, "room_capability_context", {}), (m, "_score_options", {}), (m, "_schedule_identity", None),
            (m.office_booking, "after_room_score", None), (lamp_review, "interactive", False),
        ):
            self.enterContext(patch.object(obj, attr, return_value=value))
        self.lookup = self.enterContext(patch.object(lamp_review, "lookup", return_value=None))
        inventory = [(r["label"],r["display_name"]) for r in self.before["devices"]]
        fingerprint = hashlib.sha256(json.dumps(inventory, ensure_ascii=False, separators=(",",":")).encode()).hexdigest()[:24]
        self.group = dict(target="group", group=f"选定灯具/{fingerprint}/3", members=["l0","l1"])
        def run(row):
            with patch.object(m, "score_initial_room", return_value=self.result | row):
                return m._route_room(self.request, self.policy, self.text, "user", [], True, {}, {},
                                     time.perf_counter(), NS()).result[0].content
        return run

    def test_pair_cannot_turn_mixed_directions_into_a_uniform_or_partial_command(self):
        run = self.pair_fixture()
        for proposal in (self.group, self.group | dict(action="turn_off"), {}, dict(target="clarify", action="clarify")):
            reply = run(proposal)
            self.assertIn("壁灯打开，吊灯关闭", reply)
            self.assertIn("均未操作", reply)
        self.text = "吊灯关闭，把壁灯亮度调到40%"
        self.goals["壁灯"] = dict(op="bright", value=40)
        self.assertIn("吊灯关闭，壁灯亮度调到 40%", run(dict(action="dim", room_brightness={})))
        self.assertTrue(all("offer" not in call.kwargs for call in self.lookup.call_args_list))
        self.assertEqual(self.post.call_count, 5)
        self.dispatch.assert_not_called()
        self.score.assert_not_called()

    def test_mixed_brightness_reports_both_unexecuted_and_distinguishes_a_dark_lamp(self):
        run = self.pair_fixture()
        self.text = "把壁灯调到40%，关吊灯"
        self.goals["壁灯"] = dict(op="bright", value=40)
        for power in (False, True):
            self.before["devices"][0]["state"]["power"] = power
            reply = run(dict(action="dim"))
            self.assertIn("壁灯亮度调到 40%，吊灯关闭", reply)
            self.assertIn("两盏灯均未操作", reply)
            self.assertIn("请分开发送", reply)
            self.assertEqual("壁灯关着" in reply, not power)
        self.dispatch.assert_not_called()

    def test_named_confirmation_message_cannot_change_the_reviewed_goal(self):
        run = self.pair_fixture()
        self.text = "点亮壁灯，吊灯不用动"
        self.goals["吊灯"] = dict(op="preserve", value=None)
        clarify = dict(action="clarify", power_confirmation_required=True)
        result = run(clarify)
        self.assertIn("两盏灯均未操作", result)
        self.assertIn("单独发送「打开壁灯」", result)
        self.assertNotIn("单独发送", run(clarify | dict(target="l1")))
        self.assertNotIn("单独发送", run(dict(action="clarify")))
        self.score.assert_not_called()
        self.dispatch.assert_not_called()

    def test_pair_read_can_show_a_disagreement_but_cannot_write(self):
        run = self.pair_fixture()
        self.text = "壁灯调到35%，吊灯关掉"
        self.goals["壁灯"] = dict(op="bright", value=35)
        read = dict(action="read",target="l0")
        self.assertIn("壁灯亮度调到 35%，吊灯关闭", run(read))
        self.assertIn("均未操作", run(read))
        self.text = "壁灯和吊灯开着吗"
        self.edits = dict(evidence=dict(source="independent_pair", reason="not_immediate"))
        self.assertIn("网关读取时间", run(read))
        self.assertIn("没有发送", run(self.group))
        self.assertEqual(self.post.call_count, 4)
        self.assertIn("网关读取时间", run(read | dict(target="l2")))
        self.assertIn("网关读取时间", run(read | dict(request_purpose="read")))
        self.assertEqual(self.post.call_count, 4)
        self.dispatch.assert_not_called()
        self.score.assert_not_called()

    def test_pair_rechecks_binding_scope_before_allowing_an_unchanged_batch(self):
        run = self.pair_fixture()
        self.text = "同时打开壁灯和吊灯"
        self.goals["吊灯"]["op"] = "on"
        self.assertIn("批量预览", run(self.group))
        self.assertIn("均未操作", run(self.group | dict(members=["l0","l2"])))
        answer = self.post.side_effect
        def revoke(*args):
            reply = answer(*args)
            self.profile.unlink()
            return reply
        self.post.side_effect = revoke
        self.assertIn("没有发送", run(self.group))
        self.assertEqual(self.post.call_count, 3)
        self.dispatch.assert_not_called()

    def test_pair_malformed_or_abstained_opinion_does_not_allow_prior_suggestion(self):
        run = self.pair_fixture()
        for edit in (dict(executed=True), dict(binding="wrong"), dict(review={"target":"壁灯","power":True}),
                     dict(evidence={"source":"independent_review"}),
                     dict(evidence=self.proof | dict(goals={"壁灯":self.goals["壁灯"]})),
                     dict(evidence=self.proof | dict(goals=self.goals | {"吊灯":dict(op="bright",value=50)}))):
            self.edits = edit
            self.assertIn("没有发送", run(self.group))
        self.edits = dict(evidence=dict(source="independent_pair", reason="order"))
        self.assertIn("顺序", run(self.group))
        self.post.side_effect = TimeoutError()
        self.assertIn("没有发送", run(self.group))
        self.post.reset_mock()
        self.before["lamp_bindings"]["吊灯"]["target_handle"] = "0"*64
        self.assertIn("没有发送", run(self.group))
        self.post.assert_not_called()
        self.dispatch.assert_not_called()

    def test_pair_uses_the_primary_reader_identity_and_rechecks_it(self):
        from employee_test import room_batch
        run = self.pair_fixture()
        self.before["devices"][0]["demo_lamp"] = True
        del self.before["lamp_bindings"]["壁灯"]["target_handle"]
        self.text = "打开壁灯和吊灯"
        self.goals["吊灯"]["op"] = "on"
        def reference(row, pin, policy):
            return pin["target_handle"] if "target_handle" in pin else next(primary)
        with patch.object(room_batch, "lamp_reference", side_effect=reference):
            primary = iter(["1"*64, "1"*64])
            self.assertIn("批量预览", run(self.group))
            primary = iter(["1"*64, "0"*64])
            self.assertIn("没有发送", run(self.group))
        self.assertEqual(self.post.call_count, 2)

    def test_pair_preview_or_pending_booking_cannot_offer_a_write(self):
        run = self.pair_fixture(mode="preview")
        self.text = "打开壁灯和吊灯"
        self.goals["吊灯"]["op"] = "on"
        self.assertIn("只供预览", run(self.group))
        with patch.object(self.m.office_booking, "pending_reply", return_value=True):
            self.assertIn("没有发送", run(self.group))
        self.post.assert_called_once()
        self.dispatch.assert_not_called()

    def supervised_fixture(self):
        from employee_test import room_batch
        from configure_opposed_power_trial import reviewed_pair
        run = self.pair_fixture()
        self.file = self.folder / ".mosswork/office-lamp-binding.json"
        self.file.parent.mkdir()
        self.file.write_text(json.dumps(self.policy))
        self.profile = self.file.with_name(self.native.DAILY_FILE)
        self.profile.write_bytes(self.native.encode(self.daily))
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA":str(self.folder),
                                                 "MOSSWORK_LAMP_BINDING":str(self.file)}))
        for snapshot in (self.before, self.after):
            snapshot.update(group_lamp_power=True, group_lamp_member_goals=True)
            snapshot["devices"][1]["state"]["power"] = True
        self.m.first_room_read.return_value = self.before, dict(action="delegate", inference_ms=21)
        self.m.absolute_binding.side_effect = lambda policy, sample, row: (
            sample["lamp_bindings"][row["display_name"]]["target_handle"], dict(power=row["state"]["power"]))
        self.expected = {"壁灯":True, "吊灯":False}
        self.final = deepcopy(self.after)
        self.final["observed_at"] = (datetime.now(timezone.utc)+timedelta(milliseconds=50)).isoformat()
        for row in self.final["devices"][:2]:
            row["state"]["power"] = self.expected[row["display_name"]]
        def vote(request, frame, text):
            self.assertEqual(text, self.text)
            head, obs = frame.split("\n")
            self.assertEqual(head, "residential.lamp.observation.v1")
            obs = json.loads(obs)
            self.assertEqual(set(obs), {"lamp_name","online","power"})
            name = obs["lamp_name"]
            self.assertIs(obs["power"], not self.expected[name])
            return NS(text=json.dumps(dict(lamp_name=name, power_before=obs["power"],
                model_action="turn_on" if self.expected[name] else "turn_off",
                mode="advice", model="home-decision-9b", executed=False, inference_ms=17)))
        self.voter = self.enterContext(patch.object(self.m, "score_advice", side_effect=vote))
        def send(policy, code, text, members, score):
            self.assertEqual(score,dict(mode="advice", model="home-decision-9b", executed=False,
                                        action="set_member_power", inference_ms=34))
            self.assertEqual(text, self.text)
            self.assertEqual({m["name"]:m["goal"] for m in members}, self.expected)
            self.assertEqual([m["message"] for m in members], [room_batch.child_id(code,i) for i in range(2)])
            return [dict(status="power_observed", requested_power=m["goal"], gateway_ack=True, executed=True,
                         power_after=m["goal"], environment="office") for m in members]
        self.send_packet = self.enterContext(patch.object(self.m,"dispatch_lamp_group",side_effect=send))
        self.run_pair = lambda: run(dict(action="clarify",target="clarify"))
        self.arm_pair = lambda mode: reviewed_pair(self.folder, self.native, self.policy, self.before, self.text,
                                                   self.expected, mode=mode)
        return run

    def mixed_fixture(self, *, mode="review", daily_mode="review", lost=None, bad=None, keep=False, v2=False, whole=False):
        from employee_test import mixed_lamps as mix

        self.policy.update(
            property_control=True,
            room_property_receipts=True,
            property_web_score_key_file=self.policy["web_score_key_file"],
            property_policy_sha256="9" * 64,
        )
        run = self.supervised_fixture()
        self.daily["mode"] = daily_mode
        self.profile.write_bytes(self.native.encode(self.daily))
        self.text = "吊灯关闭，把壁灯亮度调到40%"
        self.goals["壁灯"] = dict(op="bright", value=40)
        if keep:
            self.text = "吊灯别动，把壁灯亮度调到40%"
            self.goals["吊灯"] = dict(op="preserve", value=None)
        guarded = whole or v2 or (keep and bad != "legacy")
        self.before["devices"][0]["state"]["power"] = True
        cfg = dict(
            schema=mix.WHOLE_SCHEMA if whole else mix.GUARDED_SCHEMA if guarded else mix.SCHEMA,
            daily=mix.digest(self.daily),
            mode=mode,
            kit="d" * 64,
            catalog="e" * 64,
            pairs=[dict(brightness="壁灯", power="吊灯", values=[40])],
        )
        if keep and bad not in ("legacy", "wrong_rule"):
            cfg["pairs"] = [dict(brightness="壁灯", preserve="吊灯", values=[40])]
        if bad == "both_roles":
            cfg["pairs"][0]["power"] = "吊灯"
        self.config = self.file.with_name(mix.FILE)
        self.config.write_bytes(self.native.encode(cfg))
        advice = self.post.side_effect
        self.hardware = deepcopy(self.before)
        self.actions = []
        self.after_reads = 0
        # Separate simulated samples even on Windows clocks with a coarse tick.
        start = datetime.now(timezone.utc) - timedelta(seconds=1)

        def read(*args, **kwargs):
            self.after_reads += 1
            snapshot = deepcopy(self.hardware)
            snapshot["observed_at"] = (start + timedelta(milliseconds=self.after_reads)).isoformat()
            if bad == "noise" and self.actions:
                snapshot["devices"][2]["state"]["power"] = True
            if bad == "protect_before" or (bad == "protect_after" and self.actions):
                snapshot["devices"][1]["state"]["color_temperature_kelvin"] += 100
            if bad == "stale":
                snapshot["observed_at"] = self.before["observed_at"]
            if bad == "revoked" and self.actions:
                self.config.unlink(missing_ok=True)
            return snapshot

        self.m.read_status.side_effect = read

        def post(model, ctx, policy, body):
            query = json.loads(body)
            if "mixed_plan" not in query:
                return advice(model, ctx, policy, body)
            self.assertEqual(query["text"], self.text)
            self.assertEqual(
                set(query), {"schema", "text", "request_id", "observed_at", "lamps", "mixed_plan"}
            )
            self.assertEqual(query["mixed_plan"]["labels"]["壁灯"], "l0")
            steps = [
                dict(device="吊灯", operation="off"),
                dict(device="壁灯", operation="brightness", value=40),
            ]
            if bad == "conflict":
                steps[1]["value"] = 41
            if bad == "lost_lamp":
                steps.pop()
            proof = dict(source=mix.PLANNER, steps=steps, request_binding="c" * 64, inference_ms=500)
            if guarded:
                self.assertEqual(query["mixed_plan"]["contract"], mix.GUARDED_PLANNER)
                proof.update(source=mix.GUARDED_PLANNER, preserve=["吊灯"] if keep else [])
                if keep and bad != "switch":
                    steps.pop(0)
                if bad == "missing_keep":
                    proof.pop("preserve")
                if bad == "wrong_keep":
                    proof["preserve"] = ["壁灯"]
                if bad == "empty_keep":
                    proof["preserve"] = []
            else:
                self.assertNotIn("contract", query["mixed_plan"])
            return {k: query[k] for k in ("schema", "request_id", "observed_at")} | dict(
                binding=mix.digest(query) if bad != "binding" else "1" * 64,
                executed=False,
                elapsed_ms=520,
                evidence=proof,
                review=None,
            )

        self.post.side_effect = post

        def record(name, child, receipt):
            self.actions.append((name, child))
            if lost == len(self.actions):
                raise TimeoutError("missing ack")
            receipt.update(environment="fixture", executed=True, gateway_ack=True, message=child)

        def level(policy, child, raw, rows, row, decision, *, receipt_out):
            self.assertEqual(raw, self.text)
            self.assertEqual(decision["room_brightness"]["goal"], 40)
            self.assertEqual(row["label"], "l0")
            self.hardware["devices"][0]["state"]["brightness_percent"] = 40
            record("壁灯", child, receipt_out)
            receipt_out.update(
                status="property_observed",
                property_before=70,
                property_after=40,
                label="l0",
                requested_value=40,
                other_properties_unchanged=True,
                property="brightness_percent",
                model_action="dim",
            )
            if bad == "wrong_child":
                receipt_out["message"] = "other"

        def power(
            request,
            policy,
            child,
            raw,
            history,
            sample,
            row,
            decision,
            goal,
            timings,
            *,
            receipt_out,
            reviewed_identity,
        ):
            self.assertEqual(raw, self.text)
            self.assertEqual(row["label"], "l1")
            self.assertIs(goal, False)
            self.hardware["devices"][1]["state"]["power"] = False
            record("吊灯", child, receipt_out)
            receipt_out.update(
                status="power_observed",
                requested_power=False,
                power_after=False,
                target_handle=reviewed_identity,
                lamp_name="吊灯",
                model_action="turn_off",
            )

        self.enterContext(patch.object(self.m, "request_property", side_effect=level))
        self.dispatch.side_effect = power
        return lambda **edits: run(
            dict(
                action="clarify",
                target="clarify",
                room_model_format="scenes/lamp_goals",
                compound_kelvin_supported=True,
            )
            | edits
        )

    def named_abstention(self, target="l0"):
        return dict(target=target, room_model_format="lamp_goals", scene_routing_ms=4)

    def test_whole_plan_named_brightness_and_protected_lamp(self):
        run = self.mixed_fixture(whole=True, keep=True)
        before = deepcopy(self.hardware["devices"][1])
        self.assertIn("确认 1 项变化", run(**self.named_abstention()))
        self.assertEqual(self.hardware["devices"][1], before)
        self.assertEqual(len(self.actions), 1)
        self.assertEqual(self.post.call_count, 2)

    def test_whole_plan_named_power_still_requires_both_votes(self):
        run = self.mixed_fixture(whole=True)
        self.assertIn("确认 2 项变化", run(**self.named_abstention("l1")))
        self.assertEqual(len(self.actions), 2)
        self.assertEqual(self.post.call_count, 2)

    def test_prior_profile_does_not_inherit_whole_plan_resolution(self):
        run = self.mixed_fixture(v2=True)
        self.assertIn("均未操作", run(**self.named_abstention()))
        self.assertFalse(self.actions)
        self.assertEqual(self.post.call_count, 1)

    def test_whole_plan_abstention_never_supplies_a_missing_step(self):
        run = self.mixed_fixture(whole=True, bad="lost_lamp")
        self.assertIn("没有发送", run(**self.named_abstention()))
        self.assertEqual(self.post.call_count, 2)
        self.assertFalse(self.actions)

    def test_whole_plan_requires_exact_agreement_even_when_target_identified(self):
        run = self.mixed_fixture(whole=True, bad="conflict")
        self.assertIn("没有发送", run(**self.named_abstention()))
        self.assertFalse(self.actions)

    def test_whole_plan_preview_remains_nonexecuting(self):
        run = self.mixed_fixture(whole=True, mode="preview")
        self.assertIn("预览", run(**self.named_abstention()))
        self.assertFalse(self.actions)

    def test_whole_plan_cannot_promote_other_kinds_of_primary_decisions(self):
        run = self.mixed_fixture(whole=True, keep=True)
        for patch_fields in (
            dict(target="l1"),  # Protected, not an action target.
            dict(target="l3"),
            dict(action="read"),
            dict(action="turn_off"),
            dict(action="dim"),
            dict(room_brightness={}),
            dict(room_kelvin={}),
            dict(power_confirmation_required=True),
            dict(scene_routing_ms=True),
            dict(room_model_format="scenes/lamp_goals"),
            dict(compound_kelvin_supported=False),
            dict(members=["l0"]),
        ):
            with self.subTest(patch_fields=patch_fields):
                self.assertIn("均未操作", run(**(self.named_abstention() | patch_fields)))
        self.assertIn("均未操作", run(target="l0", room_model_format="lamp_goals"))
        self.assertEqual(self.after_reads, 0)
        self.assertFalse(self.actions)

    def test_mixed_guarded_preserve_changes_only_brightness(self):
        run = self.mixed_fixture(keep=True)
        other = deepcopy(self.hardware["devices"][1])
        answer = run(**self.mixed_level_vote())
        self.assertIn("吊灯保持不变", answer)
        self.assertIn("确认 1 项变化", answer)
        self.assertEqual(self.hardware["devices"][1], other)
        self.before["devices"] = deepcopy(self.hardware["devices"])
        self.assertIn("没有重复", run())
        self.assertEqual([n for n, _ in self.actions], ["壁灯"])
        self.dispatch.assert_not_called()

    def test_mixed_guarded_off_stays_off(self):
        run = self.mixed_fixture(keep=True)
        for snap in (self.before, self.hardware):
            snap["devices"][1]["state"]["power"] = False
        self.assertIn("确认 1 项变化", run())
        self.assertEqual([n for n, _ in self.actions], ["壁灯"])
        self.dispatch.assert_not_called()

    def test_mixed_guarded_power_still_supported(self):
        self.assertIn("确认 2 项变化", self.mixed_fixture(v2=True)())
        self.assertEqual([n for n, _ in self.actions], ["壁灯", "吊灯"])

    def assert_preserve_refused(self, bad):
        run = self.mixed_fixture(keep=True, bad=bad)
        self.assertNotIn("确认 1 项变化", run(**self.mixed_level_vote()))
        self.assertFalse(self.actions)
        self.dispatch.assert_not_called()

    def test_mixed_preserve_rejects_legacy(self):
        self.assert_preserve_refused("legacy")

    def test_mixed_preserve_rejects_both_roles(self):
        self.assert_preserve_refused("both_roles")

    def test_mixed_preserve_rejects_wrong_rule(self):
        self.assert_preserve_refused("wrong_rule")

    def test_mixed_preserve_rejects_missing_keep(self):
        self.assert_preserve_refused("missing_keep")

    def test_mixed_preserve_rejects_wrong_keep(self):
        self.assert_preserve_refused("wrong_keep")

    def test_mixed_preserve_rejects_empty_keep(self):
        self.assert_preserve_refused("empty_keep")

    def test_mixed_preserve_rejects_switch(self):
        self.assert_preserve_refused("switch")

    def test_mixed_preserve_rejects_protect_before(self):
        self.assert_preserve_refused("protect_before")

    def test_mixed_preserve_rejects_conflict(self):
        self.assert_preserve_refused("conflict")

    def test_mixed_preserve_rejects_binding(self):
        self.assert_preserve_refused("binding")

    def test_mixed_preserve_refuses_incompatible_initial_direction(self):
        run = self.mixed_fixture(keep=True)
        self.assertIn("均未操作", run(target="l1", action="turn_off"))
        self.assertFalse(self.actions)

    def test_mixed_preserve_preview_cannot_authorize(self):
        self.assertIn("预览", self.mixed_fixture(keep=True, mode="preview")())
        self.assertFalse(self.actions)

    def test_mixed_preserve_drift_after_change_does_not_retry(self):
        run = self.mixed_fixture(keep=True, bad="protect_after")
        self.assertIn("尚未全部核实", run())
        self.before["devices"] = deepcopy(self.hardware["devices"])
        self.assertNotIn("确认 1 项变化", run())
        self.assertEqual([n for n, _ in self.actions], ["壁灯"])
        self.dispatch.assert_not_called()

    def test_mixed_employee_dispatch_is_complete_and_not_repeated(self):
        run = self.mixed_fixture()
        self.assertIn("确认 2 项变化", run())
        self.assertEqual([n for n, _ in self.actions], ["壁灯", "吊灯"])
        self.assertEqual(len({child for _, child in self.actions}), 2)
        self.assertEqual(self.after_reads, 4)
        self.before["devices"] = deepcopy(self.hardware["devices"])
        self.assertIn("没有重复", run())
        self.assertEqual(len(self.actions), 2)

    def test_mixed_noop_and_only_remaining(self):
        run = self.mixed_fixture()
        for sample in (self.before, self.hardware):
            sample["devices"][0]["state"]["brightness_percent"] = 40
        self.assertIn("确认 1 项", run())
        self.assertEqual([n for n, _ in self.actions], ["吊灯"])

    def test_mixed_unpowered_level_stays_off(self):
        run = self.mixed_fixture()
        self.before["devices"][0]["state"]["power"] = False
        self.assertIn("当前关闭", run())
        self.assertFalse(self.actions)

    def test_mixed_rejects_partial_room_decisions(self):
        run = self.mixed_fixture()
        for proposal in (
            dict(action="turn_on", target="l0"),
            dict(room_brightness={}),
            dict(power_confirmation_required=True),
            dict(members=["l0"]),
        ):
            self.assertIn("均未操作", run(**proposal))
        self.assertEqual(self.after_reads, 0)
        self.assertFalse(self.actions)

    def mixed_level_vote(self):
        return dict(
            target="l0",
            action="dim",
            room_model_format="lamp_goals",
            scene_routing_ms=4,
            room_brightness=dict(mode="set", amount=40, goal=40, before=70, literal="40%"),
        )

    def test_mixed_three_mentions_cannot_fall_through_to_a_single_property(self):
        run = self.mixed_fixture()
        for words in ("关掉吊灯，壁灯调到40%，台灯不要动", "射灯别动，壁灯调到40%，关吊灯"):
            self.text = words
            self.assertIn("没有发送设备指令", run(**self.mixed_level_vote()))
        self.m.request_property.assert_not_called()
        self.assertFalse(self.actions)
        self.post.assert_not_called()

    def test_mixed_single_property_checks_all_registered_names_and_aliases(self):
        from employee_test.room_batch import single_property_scope_issue as issue

        room = dict(devices=[
            dict(label="色温灯1", display_name="灯带1"),
            dict(label="色温灯2", display_name="灯带2"),
            dict(label="窗帘1", display_name="窗帘"),
        ])
        selected = room["devices"][0]
        for text in ("灯带１调到40%", "色温灯1就是灯带1，亮度调到40%", "调亮一点"):
            self.assertIsNone(issue(room, selected, text))
        for text in ("灯带2调到40%", "灯带1调到40%，窗帘合上", "灯带1和色温灯2调亮",
                     "灯带10调到40%", "把灯带调到40%"):
            self.assertIn("没有发送", issue(room, selected, text))

    def test_mixed_exact_dimmer_vote_also_needs_both_complete_plans(self):
        run = self.mixed_fixture()
        self.assertIn("确认 2 项变化", run(**self.mixed_level_vote()))
        self.assertEqual([n for n, _ in self.actions], ["壁灯", "吊灯"])

    def test_mixed_matching_power_vote_also_needs_complete_plans(self):
        run = self.mixed_fixture()
        self.assertIn(
            "确认 2 项变化",
            run(target="l1", action="turn_off", room_model_format="lamp_goals", scene_routing_ms=0),
        )
        self.assertEqual([n for n, _ in self.actions], ["壁灯", "吊灯"])

    def test_mixed_routed_abstention_needs_both_complete_plans(self):
        run = self.mixed_fixture()
        self.assertIn("确认 2 项变化", run(scene_routing_ms=4, room_model_format="lamp_goals"))

    def test_mixed_exact_dimmer_vote_cannot_fill_missing_member(self):
        run = self.mixed_fixture(bad="lost_lamp")
        self.assertIn("没有发送", run(**self.mixed_level_vote()))
        self.assertFalse(self.actions)

    def test_mixed_partial_vote_cannot_override_disagreement(self):
        run = self.mixed_fixture()
        base = self.mixed_level_vote()
        level = base["room_brightness"]
        bad = [
            dict(target="l1"),
            dict(action="brighten"),
            dict(action="keep"),
            dict(action="read"),
            dict(action="turn_on", target="l1"),
            dict(power_confirmation_required=True),
            dict(confirmation=False),
            dict(members=["l0", "l1"]),
            dict(room_model_format="v5"),
            dict(scene_routing_ms=True),
            dict(scene_routing_ms=12),
            dict(scene_routing_ms=-1),
            dict(compound_kelvin_supported=1),
            dict(room_brightness={}),
        ]
        bad.extend(
            dict(room_brightness=level | {key: value})
            for key, value in (
                ("before", 69),
                ("goal", 30),
                ("goal", 40.0),
                ("literal", "30%"),
                ("mode", "delta"),
                ("amount", 39),
                ("extra", False),
            )
        )
        for patch_fields in bad:
            with self.subTest(fields=patch_fields):
                self.assertIn("均未操作", run(**(base | patch_fields)))
        self.assertEqual(self.after_reads, 0)
        self.assertFalse(self.actions)

    def test_mixed_unrelated_or_opposite_power_cannot_trigger_pair(self):
        run = self.mixed_fixture()
        for label, action in (("l1", "turn_on"), ("l2", "turn_off"), ("l0", "turn_off")):
            reply = run(target=label, action=action, room_model_format="lamp_goals", scene_routing_ms=0)
            self.assertIn("未能核对一致", reply)
            self.assertIn("均未操作", reply)
            self.assertNotIn("目前不能把调亮度", reply)
        self.assertFalse(self.actions)

    def test_mixed_uncertain_cannot_retry(self):
        run = self.mixed_fixture(lost=1)
        self.assertIn("尚未全部核实", run())
        self.before["devices"] = deepcopy(self.hardware["devices"])
        self.assertIn("没有重复", run())
        self.assertEqual([n for n, _ in self.actions], ["壁灯"])

    def test_mixed_second_lost_reports_only_confirmed_member(self):
        run = self.mixed_fixture(lost=2)
        self.assertIn("壁灯已确认并读回", run())
        self.assertEqual(len(self.actions), 2)

    def test_mixed_preview_holds(self):
        run = self.mixed_fixture(mode="preview")
        self.assertIn("预览", run())
        self.assertEqual(len(self.actions), 0)

    def test_mixed_daily_preview_holds(self):
        run = self.mixed_fixture(daily_mode="preview")
        self.assertIn("预览", run())
        self.assertEqual(len(self.actions), 0)

    def test_mixed_conflict_holds(self):
        run = self.mixed_fixture(bad="conflict")
        self.assertIn("没有发送", run())
        self.assertEqual(len(self.actions), 0)

    def test_mixed_unbound_holds(self):
        run = self.mixed_fixture(bad="binding")
        self.assertIn("没有发送", run())
        self.assertEqual(len(self.actions), 0)

    def test_mixed_partial_holds(self):
        run = self.mixed_fixture(bad="lost_lamp")
        self.assertIn("没有发送", run())
        self.assertEqual(len(self.actions), 0)

    def test_mixed_stale_holds(self):
        run = self.mixed_fixture(bad="stale")
        self.assertIn("没有发送", run())
        self.assertEqual(len(self.actions), 0)

    def test_mixed_drift_holds(self):
        run = self.mixed_fixture(bad="noise")
        self.assertIn("尚未全部核实", run())
        self.assertEqual(len(self.actions), 1)

    def test_mixed_revoked_holds(self):
        run = self.mixed_fixture(bad="revoked")
        self.assertIn("尚未全部核实", run())
        self.assertEqual(len(self.actions), 1)

    def test_mixed_wrong_child_holds(self):
        run = self.mixed_fixture(bad="wrong_child")
        self.assertIn("尚未全部核实", run())
        self.assertEqual(len(self.actions), 1)

    def test_pair_approval_allows_only_two_independent_member_votes_and_one_packet(self):
        self.supervised_fixture()
        with self.arm_pair("preview"):
            self.assertIn("双灯彩排通过", self.run_pair())
        self.send_packet.assert_not_called()
        with self.arm_pair("supervised"):
            self.m.read_status.side_effect = [self.after,self.final,self.after]
            self.assertIn("确认 2 项变化", self.run_pair())
            self.assertIn("已受理", self.run_pair())
        self.send_packet.assert_called_once()
        self.assertEqual(self.voter.call_count,6)
        self.assertFalse(self.file.with_name(self.native.PAIR_FILE).exists())
        self.dispatch.assert_not_called()

    def test_pair_no_approval_on_a_different_request_or_a_contradictory_room_decision(self):
        run = self.supervised_fixture()
        with self.arm_pair("supervised"):
            self.assertIn("均未操作",run(self.group))
            self.assertIn("均未操作",run(dict(target="l0",action="read")))
            self.text += "！"
            self.assertIn("均未操作",self.run_pair())
        self.voter.assert_not_called()
        self.send_packet.assert_not_called()

    def test_pair_invalid_member_score_or_change_during_preflight_stops_the_packet(self):
        self.supervised_fixture()
        vote = self.voter.side_effect
        with self.arm_pair("supervised"):
            for edit in (dict(model_action="keep"),dict(model_action="turn_off"),dict(executed=True),
                         dict(power_before=1),dict(lamp_name="吊灯"),dict(inference_ms=True)):
                self.voter.side_effect = lambda *a: NS(text=json.dumps(json.loads(vote(*a).text) | edit))
                self.assertIn("没有发送",self.run_pair())
            self.voter.side_effect = vote
            self.after["devices"][3]["state"]["power"] = True
            self.assertIn("没有发送", self.run_pair())
            self.after["devices"][3]["state"]["power"] = False
            self.after["group_lamp_member_goals"] = False
            self.assertIn("没有发送", self.run_pair())
        self.send_packet.assert_not_called()

    def test_pair_timeout_is_uncertain_and_never_a_retry(self):
        self.supervised_fixture()
        self.send_packet.side_effect = TimeoutError("no response")
        with self.arm_pair("supervised"):
            self.assertIn("尚未核实", self.run_pair())
            self.assertIn("已受理", self.run_pair())
        self.send_packet.assert_called_once()

    def test_pair_acknowledgements_do_not_replace_full_room_readback(self):
        self.supervised_fixture()
        self.final["devices"][2]["state"]["brightness_percent"] -= 1
        self.m.read_status.side_effect = [self.after,self.final]
        with self.arm_pair("supervised"):
            self.assertIn("未完全匹配", self.run_pair())
        self.send_packet.assert_called_once()

    def test_pair_expired_or_replaced_approval_is_not_a_grant(self):
        self.supervised_fixture()
        marker = self.file.with_name(self.native.PAIR_FILE)
        with self.arm_pair("supervised"):
            raw = marker.read_bytes()
            try:
                for edit in (dict(until=int(time.time())-1), dict(digest="f"*64), dict(until=True),
                             dict(mode="allow"),dict(nonce="x")):
                    marker.write_bytes(self.native.encode(json.loads(raw) | edit))
                    self.run_pair()
            finally:
                marker.write_bytes(raw)
        self.voter.assert_not_called()
        self.send_packet.assert_not_called()

    def test_pair_nonce_cannot_be_spent_twice_with_distinct_messages(self):
        self.supervised_fixture()
        self.m.read_status.side_effect = [self.after,self.final,self.after]
        with self.arm_pair("supervised"):
            def run(key):
                return self.m._pair_review(self.request, NS(), self.policy, self.text, [], self.before,
                        self.result | dict(target="clarify",action="clarify"), {}, supervised_message=key)
            self.assertIn("确认 2 项变化", run("one").result[0].content)
            self.assertIn("没有重复发送", run("two").result[0].content)
        self.send_packet.assert_called_once()

    def standing_fixture(self, *, direct=True):
        from configure_opposed_power import configure_pairs
        self.supervised_fixture()
        self.registration = self.file.with_name(self.native.PAIR_DAILY_FILE)
        self.configure = lambda mode, prior=None, pairs=(("壁灯","吊灯"),), apply=True: configure_pairs(
            self.folder, self.native, self.m, self.policy, self.before, pairs, mode, expected=prior, apply=apply)
        self.preview_hash = self.configure("preview")
        if direct:
            self.direct_hash = self.configure("direct", self.preview_hash)

    def planned_fixture(self, *, direct=True):
        from configure_opposed_power import configure_pairs
        from employee_test import mixed_lamps

        self.planned_turn = self.supervised_fixture()
        self.registration = self.file.with_name(self.native.PAIR_DAILY_FILE)
        self.planner = dict(kit="b"*64, catalog="d"*64)
        self.configure_plan = lambda mode, digest, pins: configure_pairs(
            self.folder, self.native, self.m, self.policy, self.before, [["壁灯","吊灯"]], mode,
            expected=digest, apply=True, planner=pins)
        self.preview_hash = self.configure_plan("preview", None, self.planner)
        if direct:
            self.direct_hash = self.configure_plan("direct", self.preview_hash, self.planner)
        vote = self.post.side_effect
        self.receipts = []
        self.before["observed_at"] = (datetime.now(timezone.utc)-timedelta(milliseconds=100)).isoformat()
        self.result["observed_at"] = self.before["observed_at"]
        self.after["observed_at"] = datetime.now(timezone.utc).isoformat()
        self.final["observed_at"] = (datetime.now(timezone.utc)+timedelta(milliseconds=50)).isoformat()
        self.plan_proof = dict(source=mixed_lamps.LIGHTING_PLANNER, inference_ms=45,
                          steps=[dict(device="吊灯",operation="off"),dict(device="壁灯",operation="on")],
                          preserve=[], request_binding="3"*64)
        self.mutate = lambda data: data

        def answer(model, ctx, policy, body):
            q = json.loads(body)
            if "mixed_plan" not in q:
                return vote(model, ctx, policy, body)
            self.receipts.append(q)
            self.assertEqual(q["text"], self.text)
            self.assertEqual(set(q), {"schema","text","request_id","observed_at","lamps","mixed_plan"})
            self.assertEqual(q["mixed_plan"], dict(self.planner, contract=mixed_lamps.LIGHTING_PLANNER,
                labels={row["display_name"]:row["label"] for row in self.before["devices"]
                        if row["product_type"]==3}))
            result = {k:q[k] for k in ("schema","request_id","observed_at")}
            return self.mutate(dict(result,binding=hashlib.sha256(body).hexdigest(),executed=False,
                                    elapsed_ms=55,evidence=self.plan_proof,review=None))

        self.post.side_effect = answer

    def test_planned_pair_accepts_only_valid_primary_metadata_for_null_or_clarify(self):
        self.planned_fixture(direct=False)
        base = dict(action="clarify", target=None, room_model_format="lamp_goals",
                    compound_kelvin_supported=True, scene_routing_ms=3)
        for target in (None, "clarify"):
            for change in (dict(target_power=True), dict(target="l0"), dict(scene_routing_ms=12),
                           dict(scene_routing_ms=True), dict(room_model_format="v4"),
                           dict(compound_kelvin_supported=False), dict(unexpected="effect")):
                self.planned_turn(dict(base, target=target) | change)
        self.assertEqual(self.receipts, [])
        self.voter.assert_not_called()
        self.assertIn("双灯彩排通过", self.planned_turn(base))
        self.assertEqual(len(self.receipts), 1)
        self.send_packet.assert_not_called()

    def test_planned_pair_rechecks_both_members_and_replays_receipt(self):
        self.planned_fixture()
        self.m.read_status.side_effect = [self.after,self.final,self.after]
        self.assertIn("确认 2 项变化",self.run_pair())
        self.assertIn("已受理",self.run_pair())
        self.assertEqual(len(self.receipts),2)
        self.assertNotEqual(self.receipts[0]["request_id"], self.receipts[1]["request_id"])
        self.send_packet.assert_called_once()

    def test_planned_pair_refreshes_a_slow_first_opinion_before_planning(self):
        self.planned_fixture()
        fresh = deepcopy(self.before)
        self.before["observed_at"] = (datetime.now(timezone.utc)-timedelta(seconds=4)).isoformat()
        self.result["observed_at"] = self.before["observed_at"]
        changed = deepcopy(fresh)
        changed["devices"][2]["state"]["power"] = True
        self.m.read_status.side_effect = [changed, fresh, self.after, self.final]
        self.assertIn("没有发送", self.run_pair())
        self.assertEqual(self.receipts, [])
        self.voter.assert_not_called()
        self.send_packet.assert_not_called()
        self.assertIn("确认 2 项变化", self.run_pair())
        self.assertEqual(self.receipts[0]["observed_at"], fresh["observed_at"])
        self.send_packet.assert_called_once()

    def test_planned_preview_cannot_change_planner_or_downgrade_on_promotion(self):
        self.planned_fixture(direct=False)
        self.assertIn("双灯彩排通过",self.run_pair())
        for pins in (None, {}, dict(self.planner,kit="a"*64),dict(self.planner,catalog="x"*64)):
            with self.assertRaises(ValueError):
                self.configure_plan("direct", self.preview_hash, pins)
        self.assertEqual(self.native.standing_pair(self.daily)["mode"], "preview")
        self.send_packet.assert_not_called()

    def test_planned_pair_disagreement_cannot_fall_back_to_original_pair(self):
        self.planned_fixture()
        original = self.plan_proof
        for patch_data in (dict(steps=original["steps"][:1]),dict(steps=original["steps"][:1]*2),
                           dict(steps=[dict(device="射灯", operation="on"),original["steps"][0]]),
                           dict(source="home.room.mixed.v2"),dict(preserve=["台灯"]),
                           dict(steps=[dict(device="吊灯",operation="on"),original["steps"][1]])):
            self.plan_proof = original | patch_data
            self.assertIn("没有发送",self.run_pair())
        self.plan_proof = original
        for extra in (dict(binding="e"*64),dict(executed=True),dict(observed_at="stale"),dict(error="unavailable")):
            self.mutate = lambda data: data | extra
            self.assertIn("没有发送",self.run_pair())
        self.assertEqual(len(self.receipts),10)
        self.voter.assert_not_called()
        self.send_packet.assert_not_called()

    def test_planned_pair_revocation_during_planning_stops_before_votes(self):
        self.planned_fixture()
        def revoke(data):
            self.configure_plan("disable", self.direct_hash, None)
            return data
        self.mutate = revoke
        self.assertIn("没有发送",self.run_pair())
        self.assertEqual(len(self.receipts),1)
        self.voter.assert_not_called()
        self.send_packet.assert_not_called()

    def test_standing_profile_cannot_skip_preview_or_add_lamps(self):
        self.standing_fixture(direct=False)
        self.assertIn("双灯彩排通过", self.run_pair())
        self.send_packet.assert_not_called()
        for digest, pairs in (("b"*64, [["壁灯","吊灯"]]), (self.preview_hash,[["壁灯","射灯"]]),
                              (self.preview_hash,[["壁灯","台灯"],["壁灯","吊灯"]]),
                              (self.preview_hash,[["壁灯","壁灯"]]), (self.preview_hash,[])):
            with self.assertRaises(ValueError):
                self.configure("direct",digest,pairs)
        self.configure("disable", self.preview_hash)
        with self.assertRaises(ValueError):
            self.configure("direct")
        self.assertFalse(self.registration.exists())
        self.assertIn("均未操作", self.run_pair())

    def test_standing_profile_checks_snapshot_bindings_and_direction_grants(self):
        self.standing_fixture(direct=False)
        self.assertEqual(self.configure("direct",self.preview_hash,apply=False),self.preview_hash)
        self.before["group_lamp_member_goals"] = False
        with self.assertRaises(ValueError):
            self.configure("direct", self.preview_hash)
        self.before["group_lamp_member_goals"] = True
        self.before["lamp_bindings"]["壁灯"]["target_handle"] = "d"*64
        with self.assertRaises(ValueError):
            self.configure("direct", self.preview_hash)
        self.daily["targets"]["壁灯"]["powers"] = [True]
        with self.assertRaises(ValueError):
            self.native.validate_pairs(self.daily, [["吊灯","壁灯"]])
        self.assertFalse(self.send_packet.called)

    def test_standing_profile_does_not_store_text_or_provide_an_answer(self):
        self.standing_fixture()
        registration = json.loads(self.registration.read_bytes())
        self.assertEqual(set(registration), {"schema","profile","mode","pairs","nonce"})
        self.assertEqual(registration["pairs"],[["吊灯","壁灯"]])
        self.text = "关一下吊灯，同时开壁灯，谢谢"
        self.m.read_status.side_effect = [self.after,self.final,self.after]
        self.assertIn("确认 2 项变化", self.run_pair())
        self.assertIn("已受理", self.run_pair())
        self.send_packet.assert_called_once()
        self.assertEqual(self.send_packet.call_args.args[2], self.text)
        self.assertEqual(self.registration.read_bytes(), self.native.encode(registration))
        self.configure("disable",self.direct_hash)
        self.assertIn("均未操作", self.run_pair())

    def test_standing_profile_for_other_pair_or_stale_grant_makes_no_packet(self):
        self.standing_fixture()
        old = json.loads(self.registration.read_bytes())
        for edit in ({"profile":"0"*64},{"pairs":[["台灯","射灯"]]},{"pairs":[["壁灯","吊灯"]]},
                     {"mode":"execute"},{"text":self.text},{"nonce":None}):
            self.registration.write_bytes(self.native.encode(old|edit))
            self.run_pair()
        self.registration.write_bytes(b"null")
        self.run_pair()
        self.registration.write_bytes(self.native.encode(old))
        self.file.with_name(self.native.PAIR_FILE).write_bytes(b"{}")
        self.run_pair()
        self.voter.assert_not_called()
        self.send_packet.assert_not_called()

    def test_standing_revocation_during_vote_prevents_dispatch(self):
        self.standing_fixture()
        previous = self.voter.side_effect
        def disable(*args):
            if self.registration.exists():
                self.configure("disable",self.direct_hash)
            return previous(*args)
        self.voter.side_effect = disable
        self.assertIn("没有发送",self.run_pair())
        self.send_packet.assert_not_called()

    def test_standing_accepts_only_pure_abstention_not_hold_or_partial_target(self):
        from configure_opposed_power import configure_pairs
        run = self.supervised_fixture()
        configure_pairs(self.folder, self.native, self.m, self.policy, self.before,
                        [["吊灯","壁灯"]],"preview",apply=True)
        for extra in (dict(target="l0"), dict(request_purpose="help"), dict(target_power=True),
                      dict(action="hold"), dict(action="turn_off",target="l0"), dict(action="read",target="l1")):
            run(dict(action="clarify",target=None) | extra)
        self.voter.assert_not_called()
        self.assertIn("双灯彩排通过",run(dict(action="clarify",target=None)))
        self.send_packet.assert_not_called()

    def test_standing_after_uncertain_reply_blocks_distinct_new_message(self):
        self.standing_fixture()
        self.send_packet.side_effect = TimeoutError()
        self.assertIn("尚未核实",self.run_pair())
        reply = self.m._pair_review(self.request, NS(), self.policy, self.text, [], self.before,
            self.result | dict(target="clarify",action="clarify"), {}, supervised_message="new")
        self.assertIn("没有重复发送",reply.result[0].content)
        self.send_packet.assert_called_once()

    def test_standing_pair_requires_newer_preflight_and_accepts_distinct_new_message(self):
        self.standing_fixture()
        self.m.read_status.side_effect = [self.after,self.final,self.after]
        self.assertIn("确认 2 项变化",self.run_pair())
        def submit(key):
            return self.m._pair_review(self.request, NS(), self.policy, self.text, [], self.before,
                self.result | dict(target="clarify",action="clarify"), {}, supervised_message=key).result[0].content
        self.assertIn("没有重复发送",submit("stale"))
        self.text = "吊灯关闭，壁灯打开"
        for index, frame in enumerate((self.before,self.after,self.final), start=1):
            frame["observed_at"] = (datetime.now(timezone.utc)+timedelta(milliseconds=100*index)).isoformat()
        self.assertIn("无法核实", submit("old-score"))
        self.result["observed_at"] = self.before["observed_at"]
        self.m.read_status.side_effect = [self.after,self.final]
        self.assertIn("确认 2 项变化",submit("next"))
        self.assertEqual(self.send_packet.call_count,2)

    def test_standing_keep_can_only_preserve_a_verified_goal(self):
        self.standing_fixture()
        old = self.voter.side_effect
        def keep(request,frame,text):
            obs = json.loads(frame.split("\n")[1])
            if obs["lamp_name"] != "吊灯":
                return old(request,frame,text)
            return NS(text=json.dumps(dict(lamp_name="吊灯", power_before=obs["power"], model_action="keep",
                      mode="advice", model="home-decision-9b", executed=False, inference_ms=17)))
        self.voter.side_effect = keep
        self.assertIn("没有发送",self.run_pair())
        self.send_packet.assert_not_called()
        for frame in (self.before,self.after):
            frame["devices"][1]["state"]["power"] = False
        send = self.send_packet.side_effect
        def only_one(*args):
            first, second = send(*args)
            self.assertIs(args[3][1]["before"],args[3][1]["goal"])
            return [first,second | dict(status="already_at_state",executed=False,gateway_ack=False)]
        self.send_packet.side_effect = only_one
        self.m.read_status.side_effect = [self.after,self.final]
        self.assertIn("确认 1 项变化",self.run_pair())
        self.send_packet.assert_called_once()

    def test_pair_signed_packet_validates_both_member_receipts_in_order(self):
        from employee_test import lamp_score_receipt as wire
        self.setup_daily()
        policy = self.policy | dict(host="127.0.0.1",port=1,service_key="fake")
        members = [dict(message="group-"+k*64, name=name, handle=handle, before=not goal, goal=goal)
                   for k,name,handle,goal in [("a","壁灯",None,True),("b","吊灯","c"*64,False)]]
        score = dict(action="set_member_power",mode="advice",model="home-decision-9b",executed=False,inference_ms=30)
        with patch.object(self.m.http.client,"HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            receipts = [dict(status="power_observed",message=m["message"],environment="office",lamp_name=m["name"],
                             target_handle=m["handle"],requested_power=m["goal"],power_after=m["goal"],
                             gateway_ack=True,executed=True,model_action="turn_on" if m["goal"] else "turn_off")
                        for m in members]
            for items in (receipts,receipts[::-1]):
                response.read.return_value = json.dumps(dict(message="msg",status="verified",members=items,
                                                              packet_acknowledged=True)).encode()
                def send():
                    return self.m.dispatch_lamp_group(policy,"msg",self.text,members,score)
                if items is receipts:
                    self.assertEqual(send(),receipts)
                else:
                    with self.assertRaises(ValueError):
                        send()
            method, path, data, _ = conn.return_value.request.call_args.args
            self.assertEqual((method,path),("POST","/absolute-lamp-group"))
            advice = json.loads(data)["advice"]
            context = wire.request_digest(policy["actor"],policy["thread"],"msg",self.text)
            self.assertEqual(wire.verify_lamp_group(policy["web_score_key_file"],advice,context)["members"],members)
            advice["members"][0]["goal"] = False
            with self.assertRaises(ValueError):
                wire.verify_lamp_group(policy["web_score_key_file"],advice,context)

    def test_blind_veto_or_wrong_mode_never_retries_a_different_route(self):
        self.single_target()
        self.post.side_effect = self.independent
        for i, changes in enumerate((
            {"review":None}, {"review":{"target":"吊灯","power":True}},
            {"review":{"target":"壁灯","power":False}}, {"review":{"target":"壁灯","power":1}},
            {"evidence":None}, {"evidence":{"source":"other"}}, {"binding":"old"}, {"executed":True},
        ), 1):
            self.edits = changes
            self.invoke()
            self.assertEqual(self.post.call_count, i)
        self.score.assert_not_called()
        self.dispatch.assert_not_called()

    def test_blind_vote_only_applies_to_an_exact_observation_and_one_named_lamp(self):
        self.single_target()
        exact = self.native.exact_room_power
        self.assertEqual(exact(self.text, self.before, self.result), ("壁灯", True))
        for raw in ("开壁灯，吊灯别动", "开灯", "打开吊灯"):
            self.assertIsNone(exact(raw, self.before, self.result))
        for change in (dict(action="keep"), dict(action="clarify"), dict(target="l3"), dict(members=[]),
                       dict(request_purpose="rule"), dict(room_kelvin={}), dict(room_brightness={}),
                       dict(same_lamp_open=True), dict(observed_at="old"), dict(model="other"),
                       dict(executed=True), dict(mode="other"), dict(inference_ms=True)):
            self.assertIsNone(exact(self.text, self.before, self.result | change))

    def test_disabled_and_preview_never_execute(self):
        self.assertIsNone(self.invoke())
        self.post.assert_not_called()
        self.enable()
        result = self.invoke()
        self.assertIn("单灯彩排通过", result.result[0].content)
        self.post.assert_called_once()
        self.dispatch.assert_not_called()

    def test_original_employee_evidence_preserved(self):
        self.enable(mode="supervised")
        self.assertEqual(self.invoke(), "dispatch")
        args = self.dispatch.call_args
        self.assertEqual(args.args[2:4], ("msg", self.text))
        self.assertIs(args.args[5], self.after)
        self.assertIs(args.args[7], self.fresh)
        self.score.assert_called_once_with(self.request, self.after, self.text)
        self.assertIs(args.args[8], True)
        self.assertTrue(args.kwargs["direct"])

    def test_named_abstention_is_a_comparison_only_even_with_matching_fresh_score(self):
        self.result["action"] = "clarify"
        self.named_votes = {"待确认目标": "壁灯", "逐灯复核": {"壁灯": "turn_on", "吊灯": "keep"}}
        self.enable()
        reply = self.invoke().result[0].content
        self.assertIn("仅供对照", reply)
        self.assertIn("保持吊灯不变", reply)
        self.assertNotIn("彩排通过", reply)
        self.score.assert_called_once_with(self.request, self.after, "打开壁灯")
        self.enable(mode="supervised")
        self.assertIn("没有发送", self.invoke().result[0].content)
        self.assertEqual(self.score.call_count, 1)
        self.dispatch.assert_not_called()

    def test_partial_or_conflicting_named_votes_never_qualify(self):
        self.enable()
        self.result["action"] = "clarify"
        for change in ({}, {"壁灯":"turn_on"}, {"壁灯":"turn_on","吊灯":"turn_off"},
                       {"壁灯":"turn_on","吊灯":"keep","台灯":"keep"}):
            self.named_votes = {"待确认目标":"壁灯", "逐灯复核":change}
            self.assertNotIn("仅供对照", self.invoke().result[0].content)
        self.named_votes = {"待确认目标":"壁灯", "逐灯复核":{"壁灯":"turn_on","吊灯":"keep"}}
        for change in (dict(action="hold"), dict(target="l1"), dict(request_purpose="rule")):
            original = self.result
            self.result = original | change
            self.assertNotIn("仅供对照", self.invoke().result[0].content)
            self.result = original
        self.score.assert_not_called()
        self.dispatch.assert_not_called()

    def test_named_preview_requires_fresh_identity_and_action(self):
        self.enable()
        self.result["action"] = "clarify"
        self.named_votes = {"待确认目标":"壁灯", "逐灯复核":{"壁灯":"turn_on","吊灯":"keep"}}
        for change in (dict(action="turn_off"), dict(target="l1"), dict(observed_at=self.before["observed_at"])):
            self.score.return_value = self.fresh | change
            self.assertNotIn("仅供对照", self.invoke().result[0].content)
        self.assertEqual(self.score.call_count, 3)
        self.dispatch.assert_not_called()

    def test_rejects_wrong_or_old_confirmation(self):
        self.enable(mode="supervised")
        for change in ({"action":"turn_off"}, {"target":"l1"}, {"observed_at":self.before["observed_at"]}):
            self.score.return_value = self.fresh | change
            self.invoke()
        self.dispatch.assert_not_called()

    def test_preview_also_requires_a_signable_sample(self):
        self.enable()
        stamp = (datetime.now(timezone.utc) - timedelta(seconds=3)).isoformat()
        self.after["observed_at"] = self.fresh["observed_at"] = stamp
        self.assertNotIn("彩排通过", self.invoke().result[0].content)
        self.score.assert_called_once()
        self.dispatch.assert_not_called()

    def test_changed_frame_changed_gate_or_cancel_stops(self):
        self.enable(mode="supervised")
        self.after["devices"][1]["state"]["power"] = True
        self.invoke()
        self.after["devices"][1]["state"]["power"] = False
        self.enable(mode="supervised", until=0)
        self.invoke()
        self.enable(mode="supervised")
        self.request.runtime = NS(control=NS(drain_requested=True))
        self.invoke()
        self.dispatch.assert_not_called()

    def test_cannot_expand_authority_or_drop_preserved_lamp(self):
        self.enable(mode="supervised")
        for change in (dict(binding="x"), dict(request_id="y"), dict(review={"target":"吊灯","power":True}),
                       dict(review={"target":"壁灯","power":1}),dict(executed=True),dict(evidence={}),dict(review=None)):
            self.edits = change
            self.assertIsNotNone(self.invoke())
        self.edits = {}
        self.text = "请点亮壁灯，台灯维持原样"
        self.invoke()
        self.dispatch.assert_not_called()

    def test_conflicting_positive_never_replaced(self):
        self.enable(mode="supervised")
        self.result.update(target="l1")
        self.invoke()
        self.result.update(target="l0",action="hold")
        self.invoke()
        self.dispatch.assert_not_called()

    def test_provider_is_pinned_and_duplicate_keys_not_accepted(self):
        model = self.request.model
        model.root_client = NS(base_url=model.openai_api_base,api_key="e"*40)
        self.assertTrue(self.native.provider(model, model.model_name, "/v1"))
        model.root_client.base_url="https://example.invalid/v1"
        with self.assertRaises(ValueError):
            self.native.provider(model, model.model_name,"/v1")
        with self.assertRaises(ValueError):
            self.native.unique([("a",1),("a",2)])
