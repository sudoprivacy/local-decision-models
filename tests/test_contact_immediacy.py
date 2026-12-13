import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_contact_immediacy import score
from home_contact_immediacy_training import generate


class ContactIntentTests(unittest.TestCase):
    def test_entire_sentence_is_preserved_in_both_orderings(self):
        raw = "一号输出这边，我只是想问怎么接通。"
        test = self

        class Recorder:
            def option_votes(self, rows, role):
                test.assertEqual(role, "contact_intent")
                test.assertEqual([r[0] for r in rows], [{"员工原话": raw}] * 2)
                test.assertEqual(list(rows[0][2]), list(reversed(rows[1][2])))
                return [False, True], 33

        self.assertEqual(score(Recorder(), raw, "contact_intent"), (None, 33))

    def test_balanced_training_has_no_exact_holdout_reuse(self):
        rows = generate(set())
        held = json.loads(rows[0]["state"])["员工原话"]
        rows = generate({held})
        utterances = {json.loads(row["state"])["员工原话"] for row in rows}
        self.assertEqual(len(utterances), 320)
        self.assertNotIn(held, utterances)
        self.assertEqual(sum(q["options"][q["gold"]].startswith("是，") for row in rows
                             for q in row["questions"]), 160)


if __name__ == "__main__":
    unittest.main()
