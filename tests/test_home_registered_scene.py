"""The site supplies scene IDs. Only a model vote can select an ID for a proposal."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from home_registered_scene import select_registered_scene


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

    def test_empty_catalog_and_ambiguous_registration(self):
        def unexpected(*_):
            self.fail("a malformed or empty catalog must not reach model scoring")
        self.assertEqual(select_registered_scene("开始", [], unexpected), (None, 0))
        for field in ("id", "name"):
            duplicate = dict(self.catalog[1])
            duplicate[field] = self.catalog[0][field]
            with self.assertRaises(ValueError):
                select_registered_scene("开始", [self.catalog[0], duplicate], unexpected)
