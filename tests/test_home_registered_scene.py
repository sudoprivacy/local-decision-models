"""The site supplies scene IDs. Only a model vote can select an ID for a proposal."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from home_registered_scene import scene_route, select_registered_scene, select_scene_by_intent_then_name


class RegisteredSceneTest(unittest.TestCase):
    def test_member_vote_retains_whole_request_and_exception_context(self):
        from home_registered_scene import scene_step_options

        raw = "执行离场，但第二路保持原状。"
        members = [
            {"label": "入口灯", "property": "power", "channel": None, "before": True, "goal": False},
            {"label": "纱帘", "property": "position_percent", "channel": None, "before": 62, "goal": 50},
            {"label": "面板", "property": "channel_power", "channel": 2, "before": True, "goal": False},
        ]
        meta = {"id": "depart", "name": "离场", "description": "关灯，窗帘半开，断开面板第二路。"}
        specs = scene_step_options(raw, {"scene": meta, "steps": members})
        for step, (state, question, choices) in zip(members, specs, strict=True):
            self.assertEqual(state["用户原话"], raw)
            self.assertEqual(state["场景说明"], meta["description"])
            self.assertEqual((state["本步骤设备"], state["通道"]), (step["label"], step["channel"]))
            self.assertEqual((state["网关当前值"], state["登记目标值"]), (step["before"], step["goal"]))
            self.assertIn("整套场景", question)
            self.assertIn("例外", question)
            self.assertIn("clarify", choices)
            self.assertIn("keep", choices)
        self.assertEqual(tuple(specs[0][2]), ("turn_on", "turn_off", "keep", "clarify"))
        self.assertEqual(specs[1][2]["position"], "移动至50%")
        self.assertEqual(tuple(specs[2][2]), ("close_contact", "open_contact", "keep", "clarify"))

    def setUp(self):
        self.catalog = [
            {"id": "r15", "name": "会客", "description": "打开桌灯"},
            {"id": "r03", "name": "休息", "description": "关闭桌灯"},
        ]

    def test_proposal_uses_the_candidates_site_id_and_keeps_the_original_text(self):
        raw = "这句话没有出现任何场景名称。"
        def choose(state, question, options):
            self.assertEqual(state["用户原话"], raw)
            self.assertEqual(set(options), {"r15", "r03", None})
            self.assertIn("打开桌灯", options["r15"])
            return "r15", 157
        for catalog in (self.catalog, self.catalog[::-1]):
            self.assertEqual(select_registered_scene(raw, catalog, choose), ("r15", 157))

    def test_no_scene_is_a_model_outcome_even_when_the_name_matches(self):
        self.assertEqual(select_registered_scene("会客", self.catalog, lambda *_: (None, 91)), (None, 91))

    def test_two_stages_keep_the_text_and_skip_name_scoring_for_a_negative_vote(self):
        def decline(state, question, options):
            self.assertEqual(set(options), {True, False})
            return False, 71
        self.assertEqual(select_scene_by_intent_then_name("会客吗", self.catalog, decline), (None, 71))

        def accept(state, question, options):
            self.assertEqual(state["用户原话"], "现在会客")
            if True in options:
                return True, 71
            self.assertEqual(options["r15"], "会客")
            return "r15", 80
        self.assertEqual(select_scene_by_intent_then_name("现在会客", self.catalog, accept), ("r15", 151))

    def test_positive_intent_without_a_name_distinguishes_devices_from_an_unspecified_scene(self):
        for subject, expected in (("devices", "delegate"), ("scene", "clarify_scene"), (None, "clarify_scene")):
            answers = iter((True, None, subject))
            def choose(state, question, options):
                self.assertEqual(state["用户原话"], "  员工的原话  ")
                answer = next(answers)
                if answer is not None:
                    self.assertIn(answer, options)
                return answer, 17
            self.assertEqual(scene_route("  员工的原话  ", self.catalog, choose), (expected, None, 51))

    def test_empty_catalog_and_ambiguous_registration(self):
        def unexpected(*_):
            self.fail("a malformed or empty catalog must not reach model scoring")
        self.assertEqual(select_registered_scene("开始", [], unexpected), (None, 0))
        for field in ("id", "name"):
            duplicate = dict(self.catalog[1])
            duplicate[field] = self.catalog[0][field]
            with self.assertRaises(ValueError):
                select_registered_scene("开始", [self.catalog[0], duplicate], unexpected)
