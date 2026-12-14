import json
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import home_room_selection
from compare_lamp_member_trial import ARMS, compare, observe, summarize
from prepare_lamp_member_trial import generate, held_cases, reserved_cases


class LampMemberComparisonTests(unittest.TestCase):
    def setUp(self):
        self.room = {"observed_at": "archive", "devices": [
            {"product_type": 3, "display_name": name, "label": f"id-{i}", "state": {"power": False}}
            for i, name in enumerate(["窗边灯1", "长桌灯", "窗边灯2", "立柱灯"])
        ]}

    def test_frozen_units_and_no_text_overlap(self):
        groups = defaultdict(dict)
        for row in generate():
            state = json.loads(row["state"])
            question, = row["questions"]
            group = groups[state["员工原话"]]
            self.assertNotIn(state["只核对这一盏"], group)
            group[state["只核对这一盏"]] = question["options"][question["gold"]]
        self.assertEqual(len(groups), 80)
        self.assertTrue(all(len(v) == 4 for v in groups.values()))
        held = held_cases(self.room)
        self.assertEqual(len({(r["fixture"], r["case"]) for r in held}), 88)
        self.assertTrue(set(groups).isdisjoint(r["text"] for r in held))
        self.assertEqual(sum(r["goal"] == "passive" for r in held), 32)
        for r in held:
            self.assertTrue(set(r["wanted"]) <= set(r["labels"]))
            self.assertEqual(bool(r["wanted"]), r["goal"] != "passive")

    def test_reserved_catalog_inverts_members_for_matched_wording(self):
        rows = reserved_cases(self.room)
        self.assertEqual(len(rows), 16)
        names = set(rows[0]["labels"])
        for start in (0, 2, 4, 6):
            left, right = rows[start:start + 2]
            self.assertEqual(left["goal"], right["goal"])
            self.assertEqual(set(left["wanted"]), names - set(right["wanted"]))
        self.assertTrue({r["text"] for r in rows}.isdisjoint(r["text"] for r in held_cases(self.room)))

    def test_composed_result_requires_exact_set_and_direction(self):
        case = held_cases(self.room)[0]
        expected = case["wanted"]
        for action, selected, ok, over in [
            ("turn_on", expected, True, False), ("turn_off", expected, False, False),
            ("turn_on", case["labels"], False, True), ("turn_on", expected[:1], False, False),
        ]:
            def submit(text, schema, room):
                self.assertEqual(text, case["text"])
                self.assertFalse(any(r["state"]["power"] for r in room["devices"]))
                return {"answer": {"executed": False, "observed_at": room["observed_at"], "action": action,
                                   "target": "group", "members": selected, "inference_ms": 7}}
            emitted = []
            compare([case], self.room, submit, lambda *_: None, emitted.append)
            self.assertEqual([r["arm"] for r in emitted], list(ARMS))
            self.assertTrue(all((r["correct"], r["overreach"]) == (ok, over) for r in emitted))

    def test_summary_refuses_partial_receipts_and_counts_paired_losses(self):
        held = held_cases(self.room)[:1]
        row = held[0]
        common = {"fixture": row["fixture"], "case": row["case"]}
        decisions = [{**common, "arm": arm, "goal": row["goal"], "action": "turn_on", "ms": 150,
                      "correct": arm == ARMS[0], "overreach": arm == ARMS[-1]} for arm in ARMS]
        roles = ["included" if k in row["wanted"] else "unchanged" for k in row["labels"]]
        membership = [{**common, "arm": arm, "roles": roles, "labels": row["labels"]} for arm in ARMS[1:]]
        outcome = summarize(held, decisions, membership, [decisions[-1]])["archived"][ARMS[-1]]
        self.assertEqual((outcome["losses"], outcome["new_overreach"], outcome["exact_roles"]), (1, 1, 1))
        self.assertEqual(outcome["wrong_action_without_member_stage"], 0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(held, decisions[1:], membership, [])

    def test_template_ablation_is_scoped_and_pairs_identical_rooms(self):
        from types import SimpleNamespace
        from compare_lamp_template_ablation import catalog_without_lamp_templates, compare as compare_templates

        module = SimpleNamespace(lamp_setting=lambda *_: "level", named_lamp_power_observation=lambda *_: "on",
                                 contact_observation=lambda *_: "contact")
        with catalog_without_lamp_templates(module):
            self.assertIsNone(module.lamp_setting("raw"))
            self.assertIsNone(module.named_lamp_power_observation("raw", "target", {}))
            self.assertEqual(module.contact_observation("raw"), "contact")
        self.assertEqual(module.lamp_setting("raw"), "level")

        observations = []
        def submit(text, snapshot):
            observations.append((text, json.dumps(snapshot, sort_keys=True)))
            return {"answer": {"action": "clarify", "target": "clarify", "executed": False,
                               "observed_at": snapshot["observed_at"], "inference_ms": 1}}
        output = []
        compare_templates(self.room, submit, lambda *_: None, output.append)
        self.assertEqual(len(output), 88)
        self.assertEqual(observations[::2], observations[1::2])
        self.assertTrue(all(r["target_and_action_ok"] == (r["goal"] == "passive") for r in output))

    def test_field_tracer_preserves_parser_and_model_results(self):
        from types import SimpleNamespace
        from trace_lamp_member_advice import track

        scorer = SimpleNamespace(choose=lambda *_: ("x", 3), option_votes=lambda *_: (iter(["v"]), 5))
        parser = SimpleNamespace(lamp_setting=lambda text: ("name", "brightness", 60),
                                 contact_observation=lambda *_: None, named_lamp_power_observation=lambda *_: None)
        text = "请把测试灯的亮度设为60%"
        with track(scorer, text, parser) as counts:
            self.assertEqual(parser.lamp_setting(text)[2], 60)
            self.assertIsNone(parser.contact_observation(text))
            self.assertEqual(scorer.choose({"原话": text}, {}), ("x", 3))
            votes, elapsed = scorer.option_votes([({"input": [text]}, "scope", {})], "test")
            self.assertEqual((list(votes), elapsed), (["v"], 5))
        self.assertEqual(counts["raw_in_state"], 2)
        self.assertEqual(counts["lamp_setting_matches"], 1)
        self.assertEqual(counts["contact_observation_matches"], 0)

    def test_only_scope_changes_adapter_and_preserves_registered_alias(self):
        scorer = Mock()
        base_votes = scorer.option_votes
        base_votes.return_value = (iter(["unchanged", "included"]), 4)
        names = ["甲", "乙"]
        text = "第一盏不用动，第二盏打开。"

        def observed(model, raw, snapshot):
            batch = lambda questions: model.option_votes(questions, "member")
            return home_room_selection.lamp_relation_vote(
                raw, names, batch, lambda *_: ("turn_on", 1), demo_name="甲"
            )
        saved = []
        result = observe(scorer, observed, text, {}, "trained_member_weights",
                         lambda n, v, c: saved.append((n, v, c)))
        self.assertEqual(result, (["preserve", "turn_on"], 5))
        self.assertEqual(saved, [(names, ["preserve", "turn_on"], 5)])
        specs, role = base_votes.call_args.args
        self.assertEqual(role, "member_trial")
        self.assertEqual([s[0]["员工原话"] for s in specs], [text, text])
        self.assertEqual(specs[0][0]["只核对这一盏"], "甲（办公室演示灯）")
        self.assertIs(scorer.option_votes, base_votes)
