import unittest
from unittest.mock import Mock

from scripts.home_recovery_review import recovery_proposal


def lamp(label):
    return {"label": label, "online": True, "product_type": 3, "state": {"power": True}}


def power_change(label):
    return {"label": label, "before": False, "after": True}


class RecoveryReviewTests(unittest.TestCase):
    def setUp(self):
        self.devices = [lamp("A"), lamp("B")]
        self.events = [power_change("A"), power_change("B")]
        self.raw = "请恢复刚才那次"

    def propose(self, *votes, latest="A"):
        self.choose = Mock(side_effect=[(vote, 10) for vote in votes])
        return recovery_proposal(self.raw, self.devices, self.events, latest, self.choose)

    def test_tied_or_conflicting_intent_never_selects_a_target(self):
        for pair in [(None, "undo"), ("undo", None), ("hold", "undo")]:
            with self.subTest(pair=pair):
                answer = self.propose(*pair)
                self.assertEqual(answer, {"action": "clarify", "target": None, "inference_ms": 20})

    def test_newest_and_explicit_target_can_be_different(self):
        for selected, wanted in [("previous", "A"), (1, "B")]:
            with self.subTest(selected=selected):
                answer = self.propose("undo", "undo", selected, selected, "yes", "yes")
                self.assertEqual(answer, {"action": "review_restore", "target": wanted,
                                          "target_power": False, "inference_ms": 60})
                calls = self.choose.call_args_list
                self.assertTrue(all(call.args[0]["员工原话"] == self.raw for call in calls))
                self.assertEqual(list(calls[2].args[2]), list(reversed(calls[3].args[2])))
                self.assertEqual(calls[0].args[0], {"员工原话": self.raw})
                self.assertEqual(calls[4].args[0]["拟撤销的已完成操作"]["操作对象"], wanted)

    def test_missing_receipt_or_conflicting_reference(self):
        self.events.pop()
        for decisions in [(1, 1), (None, 0), ("previous", 0), ("other", "other")]:
            with self.subTest(decisions=decisions):
                self.assertIsNone(self.propose("undo", "undo", *decisions)["target"])
        self.assertIsNone(self.propose("undo", "undo", "previous", "previous", latest=None)["target"])

    def test_changed_power_or_offline_with_matching_receipt(self):
        self.devices[0]["state"]["power"] = False
        self.assertEqual(self.propose("undo", "undo", 0, 0)["action"], "unavailable")
        self.devices[0]["state"]["power"] = True
        self.devices[0]["online"] = False
        self.assertEqual(self.propose("undo", "undo", 0, 0)["action"], "unavailable")

    def test_receipts_must_be_distinct_power_changes_for_known_lamps(self):
        invalid = [self.events + [power_change("A")], [power_change("C")],
                   [{"label": "A", "before": True, "after": True}]]
        for events in invalid:
            with self.subTest(events=events), self.assertRaises(ValueError):
                recovery_proposal(self.raw, self.devices, events, None, Mock(side_effect=AssertionError))
        self.devices[0]["product_type"] = 2
        with self.assertRaises(ValueError):
            self.propose()

    def test_question_has_no_referent_vote(self):
        self.assertEqual(self.propose("question", "question"),
                         {"action": "question", "target": None, "inference_ms": 20})

    def test_proposal_must_match_the_utterance_and_the_completed_change(self):
        for votes in [("yes", "no"), ("no", "no")]:
            self.assertEqual(self.propose("undo", "undo", 0, 0, *votes)["action"], "clarify")
