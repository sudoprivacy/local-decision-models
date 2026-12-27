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
