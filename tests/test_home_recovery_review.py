import unittest
from unittest.mock import Mock

from scripts.home_recovery_review import recovery_proposal


def lamp(label, *, online=True, power=True):
    return dict(label=label, product_type=3, online=online, state={"power": power})


class RecoveryReviewTests(unittest.TestCase):
    def setUp(self):
        self.raw = "恢复刚才那次"
        self.devices = [lamp("A"), lamp("B"), dict(label="C", product_type=6)]
        self.events = [dict(label=label, before=False, after=True) for label in ("A", "B")]

    def propose(self, *votes, latest="A"):
        self.choose = Mock(side_effect=[(vote, 10) for vote in votes])
        return recovery_proposal(self.raw, self.devices, self.events, latest, self.choose)

    def test_named_lamp_and_last_operation_resolve_to_their_own_verified_state(self):
        for vote, label in [(1, "B"), ("previous", "A")]:
            with self.subTest(vote=vote):
                result = self.propose(vote, vote)
                self.assertEqual(result, dict(action="review_restore", target=label, target_power=False, inference_ms=20))
                first, second = self.choose.call_args_list
                self.assertEqual(first.args[:2], second.args[:2])
                self.assertEqual(first.args[0]["员工原话"], self.raw)
                self.assertEqual(len(first.args[0]["已经执行的操作记录"]), 2)
                self.assertEqual(list(first.args[2]), list(reversed(second.args[2])))
                self.assertNotIn(2, first.args[2])

    def test_disagreement_other_scopes_and_questions_offer_no_device_operation(self):
        for left, right in [(0, 1), ("group", "group"), ("property", "property"), (None, 0), ("other", "other")]:
            with self.subTest(left=left, right=right):
                self.assertIsNone(self.propose(left, right)["target"])
        self.assertEqual(self.propose("question", "question")["action"], "question")

    def test_identity_power_and_availability_are_bound_to_the_receipt(self):
        self.events.pop()
        self.assertIsNone(self.propose(1, 1)["target"])
        self.assertIsNone(self.propose("previous", "previous", latest=None)["target"])
        self.devices[0] = lamp("A", online=False)
        self.assertEqual(self.propose(0, 0)["action"], "unavailable")
        self.devices[0] = lamp("A", power=False)
        self.assertEqual(self.propose(0, 0)["action"], "unavailable")
        self.events[0] = dict(label="A", before=True, after=False)
        self.assertIs(self.propose(0, 0)["target_power"], True)

    def test_malformed_or_duplicate_receipts_are_rejected_before_scoring(self):
        for changes in [self.events + self.events, [dict(label="C", before=False, after=True)],
                        [dict(label="A", before=True, after=True)]]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                recovery_proposal(self.raw, self.devices, changes, None, Mock(side_effect=AssertionError))
