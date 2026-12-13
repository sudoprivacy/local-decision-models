"""The site supplies scene IDs. Only a model vote can select an ID for a proposal."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from home_registered_scene import scene_route, select_registered_scene, select_scene_by_intent_then_name


class RegisteredSceneTest(unittest.TestCase):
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
        for subject, expected in (("devices", "delegate"), (None, "clarify_scene")):
            answers = iter((True, None, subject))
            def choose(state, question, options):
                self.assertEqual(state["用户原话"], "  员工的原话  ")
                answer = next(answers)
                if answer is not None:
                    self.assertIn(answer, options)
                return answer, 17
            self.assertEqual(scene_route("  员工的原话  ", self.catalog, choose), (expected, None, 51))

    def test_nonliteral_scene_needs_both_a_catalog_match_and_evidence_in_the_original(self):
        raw = "按招待来访者的那套来吧。"
        for match, support, result in ((None, None, "clarify_scene"), ("unknown", True, "clarify_scene"),
                                       ("r15", False, "clarify_scene"), ("r15", None, "clarify_scene"),
                                       ("r15", True, "run_scene")):
            with self.subTest(match=match, support=support):
                calls = []
                answers = iter((True, None, "scene", match, support))
                def choose(state, question, options):
                    self.assertEqual(state["用户原话"], raw)
                    calls.append((state, options))
                    return next(answers), 10
                action, picked, elapsed = scene_route(raw, self.catalog, choose)
                self.assertEqual((action, picked), (result, "r15" if result == "run_scene" else None))
                self.assertIn("打开桌灯", calls[3][1]["r15"])
                self.assertEqual(len(calls), 5 if match == "r15" else 4)
                self.assertEqual(elapsed, 10 * len(calls))

    def test_empty_catalog_and_ambiguous_registration(self):
        def unexpected(*_):
            self.fail("a malformed or empty catalog must not reach model scoring")
        self.assertEqual(select_registered_scene("开始", [], unexpected), (None, 0))
        for field in ("id", "name"):
            duplicate = dict(self.catalog[1])
            duplicate[field] = self.catalog[0][field]
            with self.assertRaises(ValueError):
                select_registered_scene("开始", [self.catalog[0], duplicate], unexpected)
