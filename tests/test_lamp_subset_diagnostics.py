import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_lamp_subset_review import compare, proposals
from compare_lamp_subset_scoring import cases, replay
from home_lamp_subset_review_training import generate
from prepare_lamp_subset_review_trial import frozen_plan_checks
from trace_home_scoring import instrument


class LampSubsetScoringTests(unittest.TestCase):
    def setUp(self):
        self.room = {
            "observed_at": "fixture",
            "devices": [
                {"label": f"lamp-{n}", "product_type": 3, "display_name": name, "state": {"power": False}}
                for n, name in enumerate(("货架灯1", "阅读灯", "货架灯2", "入口灯"))
            ],
        }

    def test_cases_bind_the_named_family_after_inventory_reordering(self):
        for indexes in ((0, 1, 2, 3), (1, 2, 3, 0)):
            room = {**self.room, "devices": [self.room["devices"][i] for i in indexes]}
            suite = cases(room)
            self.assertEqual((len(suite), len({x[0] for x in suite})), (38, 38))
            self.assertEqual(suite[0][2], {"lamp-0", "lamp-2"})
            self.assertEqual(next(x[2] for x in suite if x[0] == "keep_family"), {"lamp-1", "lamp-3"})

    def test_replay_rejects_extra_lamp_and_uses_original_utterance(self):
        requests = []
        rows = []

        def submit(text, schema, room):
            requests.append((text, schema))
            return {
                "answer": {
                    "executed": False,
                    "observed_at": room["observed_at"],
                    "action": "turn_on",
                    "target": "group",
                    "members": ["lamp-0", "lamp-1", "lamp-2"],
                    "inference_ms": 1,
                }
            }

        replay(self.room, ("first", "second"), lambda *_: None, submit, rows.append, limit=1)
        self.assertEqual(requests, [(cases(self.room)[0][1], "residential.room.lamp_goals.v1")] * 2)
        self.assertTrue(all(not x["correct"] and x["overreach"] for x in rows))

    def test_all_partitions_and_passive_controls(self):
        plans = list(proposals(self.room, {"lamp-0", "lamp-2"}, "turn_on"))
        self.assertEqual(len(plans), 10)
        self.assertEqual(sum(x["want"] for x in plans), 1)
        self.assertTrue(all(not x["want"] for x in proposals(self.room, set(), "passive")))

        def evaluate(specs, role):
            self.assertEqual(len(specs), 10)
            self.assertEqual(role, "default")
            return (("exact" if p["want"] else "different") for p in plans), 50

        for arm in ("original", "reworded"):
            result, cost = compare("只打开所有货架灯", plans, arm, evaluate)
            self.assertEqual(cost, 50)
            self.assertTrue(all(x["expected"] == x["accepted"] for x in result))

    def test_training_pairs_separate_text_from_proposed_members(self):
        held = {case[1] for case in cases(self.room)}
        rows = generate(held)
        self.assertEqual(len(rows), 320)
        golds = []
        slots = []
        labels_for_text = {}
        for row in rows:
            state = json.loads(row["state"])
            (q,) = row["questions"]
            gold = q["options"][q["gold"]]
            self.assertNotIn(state["员工原话"], held)
            self.assertFalse(set(state["将被操作的全部设备"]) & set(state["其余会保持原状的灯"]))
            valid = gold.startswith("两栏都正确")
            golds.append(valid)
            slots.append(q["gold"])
            labels_for_text.setdefault(state["员工原话"], set()).add(valid)
        self.assertEqual(sum(golds), 160)
        self.assertEqual(sum(slots), 160)
        self.assertGreaterEqual(sum(len(v) == 2 for v in labels_for_text.values()), 80)

    def test_frozen_review_cases_exclude_training_utterances_and_have_both_labels(self):
        checks = frozen_plan_checks(self.room)
        by_fixture = {}
        for row in checks:
            by_fixture.setdefault(row["fixture"], []).append(row)
        self.assertEqual(
            {k: len(v) for k, v in by_fixture.items()}, {"archived": 330, "renamed": 330, "new_wording": 120}
        )
        self.assertEqual(
            {k: sum(x["gold"] for x in v) for k, v in by_fixture.items()},
            {"archived": 19, "renamed": 19, "new_wording": 8},
        )
        held = {x["state"]["员工原话"] for x in checks}
        training = {json.loads(x["state"])["员工原话"] for x in generate(held)}
        self.assertTrue(held.isdisjoint(training))

    def test_tracing_does_not_consume_a_speculative_tied_vote(self):
        class Local:
            def choose(self, state, question, actions, **kwargs):
                return actions[0], 5

            def option_votes(self, specs, role):
                def values():
                    yield "first"
                    raise ValueError("second result tied")

                return values(), 9

        logged = []
        instrument(Local, lambda *row: logged.append(row))
        model = Local()
        spec = ({}, "问", {"first": "答"})
        votes, ms = model.option_votes([spec, spec], "member")
        self.assertEqual((ms, logged), (9, []))
        self.assertEqual(next(votes), "first")
        self.assertEqual(logged, [("问", "member", "first")])
        self.assertEqual(model.choose({}, {"question": "目的"}, ["read"], purpose=True), ("read", 5))
        self.assertEqual(logged[-1], ("目的", "purpose", "read"))
        with self.assertRaisesRegex(ValueError, "tied"):
            next(votes)


if __name__ == "__main__":
    unittest.main()
