import json
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_contact_direction_plan import select_plan
from home_contact_direction_plan_training import generate


class RecordedScorer:
    def __init__(self, votes):
        self.votes = votes
        self.specs = None

    def option_votes(self, specs, role):
        self.specs = specs
        assert role == "contact_plan"
        return iter(self.votes), 19


class ContactPlanTests(unittest.TestCase):
    def setUp(self):
        self.row = {"product_type": 13, "label": "面板甲", "display_name": "茶室双键",
                    "online": True, "state": {"channel_power": {"1": True, "2": False}}}
        self.room = {"devices": [self.row]}
        self.address = ("面板甲", 2)
        self.text = "请把茶室双键的第二个触点合上。"

    def call(self, votes):
        self.scorer = RecordedScorer(votes)
        answer, cost = select_plan(self.scorer, self.text, self.room, "contact_plan")
        self.assertEqual(cost, 19)
        return answer

    def test_identity_direction_before_and_verbatim_input(self):
        addr = self.address
        self.assertEqual(self.call([addr, addr, None, None]), {
            "target": "面板甲", "channel": 2, "action": "close_contact",
            "room_contact": {"channel": 2, "before": False, "goal": True}})
        specs = self.scorer.specs
        self.assertTrue(all(s[0] == {"员工原话": self.text} for s in specs))
        for left, right in ((0, 1), (2, 3)):
            self.assertEqual(list(specs[left][2]), list(reversed(specs[right][2])))
        self.assertIn("茶室双键", specs[0][2][addr])
        self.assertEqual(self.call([None, None, addr, addr]), {"target": "面板甲", "channel": 2, "action": "keep"})
        self.row["state"]["channel_power"]["2"] = True
        self.assertEqual(self.call([None, None, addr, addr])["room_contact"],
                         {"channel": 2, "before": True, "goal": False})

    def test_ambiguous_direction_order_and_unknown_state_abstain(self):
        a, b = self.address, ("面板甲", 1)
        for votes in ([a, a, b, b], [a, b, None, None], [None, None, None, None], [None, None, a, b]):
            with self.subTest(votes=votes):
                self.assertIsNone(self.call(votes))
        self.row["online"] = False
        self.assertIsNone(self.call([a, a, None, None]))
        self.row["online"] = True
        self.row["state"]["channel_power"]["2"] = None
        self.assertIsNone(self.call([a, a, None, None]))

    def test_frozen_holdout_and_balanced_labels(self):
        original = generate(set())
        holdout = json.loads(original[0]["state"])["员工原话"]
        regenerated = generate({holdout})
        texts = {json.loads(row["state"])["员工原话"] for row in regenerated}
        self.assertNotIn(holdout, texts)
        self.assertEqual(len(texts), 320)
        gold = [q["options"][q["gold"]] for row in regenerated for q in row["questions"]]
        self.assertEqual(sum(s.startswith("只闭合") for s in gold), 80)
        self.assertEqual(sum(s.startswith("只断开") for s in gold), 80)
        self.assertEqual(sum(s.startswith("没有") for s in gold), 160)


if __name__ == "__main__":
    unittest.main()
