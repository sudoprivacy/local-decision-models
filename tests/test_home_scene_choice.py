import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from home_scene_choice import propose_scene, scene_choice_question


class SceneChoiceTests(unittest.TestCase):
    def setUp(self):
        self.scenes = [
            {"id": "keep", "name": "客厅会客", "description": "保持灯光"},
            {"id": "evening-1", "name": "餐厅会客", "description": "开灯"},
        ]

    def test_catalog_order_does_not_change_model_id_or_expose_site_identifiers(self):
        raw = " 请用第二套。\n"
        for entries in [self.scenes, self.scenes[::-1]]:
            calls = []

            def choose(state, question, options):
                calls.append(question)
                self.assertEqual(state["员工原话"], raw)
                self.assertEqual(state["可用场景"], [entry["name"] for entry in entries])
                self.assertNotIn("evening-1", str(state) + question + str(list(options.values())))
                self.assertNotIn("开灯", str(state))
                self.assertEqual(len(options), 5)
                self.assertEqual(options[("run", "keep")], "立即完整执行「客厅会客」")
                return ("run", "keep"), 85

            result = propose_scene(raw, entries, choose)
            self.assertEqual(len(calls), 1)
            self.assertEqual(result, {"intent": "run", "scene_id": "keep", "inference_ms": 85, "executed": False})

    def test_name_only_never_selects_without_a_matching_vote(self):
        for vote in (None, ("run", "unregistered"), ("run", None), ("other", "keep"), ("keep", None)):
            with self.subTest(vote=vote):
                result = propose_scene("客厅会客", self.scenes, lambda *_: (vote, 33))
                self.assertEqual(result["intent"], "keep")
                self.assertIsNone(result["scene_id"])
                self.assertFalse(result["executed"])

    def test_only_model_vote_can_select_future_or_delegate(self):
        for role in ("future", "other"):
            result = propose_scene("现在执行餐厅会客", self.scenes, lambda *_: ((role, None), 10))
            self.assertEqual(result["intent"], role)
            self.assertIsNone(result["scene_id"])
            self.assertFalse(result["executed"])

    def test_invalid_inputs_never_reach_the_model(self):
        for text, catalog in (
            ("运行", []), (" ", self.scenes), (None, self.scenes),
            ("运行", self.scenes * 2), ("运行", self.scenes + [dict(self.scenes[0], id="other")]),
            ("开灯", [dict(self.scenes[0], command="open")]),
        ):
            with self.subTest(text=text, catalog=catalog), self.assertRaises(ValueError):
                propose_scene(text, catalog, lambda *_: self.fail("invalid request was scored"))

    def test_training_spec_is_the_same_as_the_inference_question(self):
        spec = scene_choice_question("接待", self.scenes)
        self.assertEqual(propose_scene("接待", self.scenes,
                                      lambda *args: (self.assertEqual(args, spec), 44))["intent"], "keep")
