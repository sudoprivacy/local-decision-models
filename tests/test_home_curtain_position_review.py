import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_curtain_position_review import (
    choose_curtain_position, curtain_position_in_scope, curtain_quantities, extract_curtain_request,
    position_label, review_curtain_alternatives, review_curtain_consensus, review_curtain_request,
)
from home_curtain_training_rows import training_rows


class CurtainPositionReviewTests(unittest.TestCase):
    def test_quantity_spans_are_exact_and_preserve_spelling(self):
        text = "不要２５％，改为七成。四分之一、三分之一、３／４ 和半成只是例子。"
        self.assertEqual(curtain_quantities(text), [
            ("２５％", 25), ("七成", 70), ("四分之一", 25), ("三分之一", Fraction(100, 3)),
            ("３／４", 75), ("半成", 5)])
        for term, amount in [("百分之四十", 40), ("九成五", 95), ("二成半", 25),
                             ("负一成半", -15), ("１００．５％", Fraction(201, 2)),
                             ("百分之二点五", Fraction(5, 2)), ("0%", 0), ("100%", 100),
                             ("102%", 102), ("一半", 50), ("1,070%", 1070), ("7e1%", 70)]:
            with self.subTest(term=term):
                self.assertEqual(curtain_quantities(term), [(term, amount)])
        self.assertEqual(curtain_quantities("撤销第2次操作；教我怎么调窗帘。"), [])
        self.assertEqual(curtain_quantities("零分之一"), [])
        self.assertEqual(curtain_quantities("设为1,07%"), [])
        self.assertEqual(curtain_quantities("设为1e999999%"), [])

    def test_model_selects_from_original_words_before_policy_is_applied(self):
        text = "  不要六成了，开度改为七成。"
        obs = {"online": True, "calibrated": True, "position": 60, "target": 60}
        def choose(state, question, keys, *, require_full_input):
            self.assertTrue(require_full_input)
            self.assertEqual(state, {"user_request": text, "device_kind": "窗帘"})
            self.assertEqual(keys, ["other", "defer", "speech", 1, 0])
            self.assertIn("原话「七成」", question["options"][3])
            return 1, 18
        value, elapsed = extract_curtain_request(choose, text, reverse=True)
        self.assertEqual((value, elapsed), (70, 18))
        self.assertIsNone(curtain_position_in_scope(value, obs, [60, 80]))
        self.assertEqual(curtain_position_in_scope(value, obs, [60, 70, 80]), 70)
        for invalid in ({"position": False}, {"online": 1}, {"target": 70}, {"calibrated": False}):
            self.assertIsNone(curtain_position_in_scope(value, {**obs, **invalid}, [60, 70, 80]))
        self.assertIsNone(curtain_position_in_scope(Fraction(141, 2), obs, [70, 71]))

    def test_no_mention_still_reaches_model_and_cannot_yield_a_number(self):
        for text in ("复述这句话。", "设为明亮一点"):
            seen = []
            def choose(state, question, keys, *, require_full_input):
                seen.append(state["user_request"])
                self.assertEqual(keys, ["speech", "defer", "other"])
                return 0, 12
            self.assertEqual(extract_curtain_request(choose, text), (None, 12))
            self.assertEqual(seen, [text])

    def test_original_request_and_enrolled_values_reach_the_model(self):
        text = "如果我说调到五成，你会怎么做？"
        observation = {"online": True, "calibrated": True, "position": 25, "target": 25}

        for reverse in (False, True):
            def choose(state, question, actions, *, require_full_input):
                self.assertTrue(require_full_input)
                self.assertEqual(state["user_request"], text)
                self.assertEqual(state["device"], {"kind": "窗帘", **observation})
                self.assertEqual(state["allowed_positions"], [25, 50])
                expected = [None, 50, 25] if reverse else [25, 50, None]
                self.assertEqual(actions, expected)
                for value, label in zip(actions, question["options"], strict=True):
                    self.assertIn("不移动" if value is None else f"{value}%", label)
                return None, 87

            self.assertEqual(choose_curtain_position(choose, text, observation, [25, 50],
                                                     reverse=reverse), (None, 87))

    def test_invalid_registration_never_reaches_the_model(self):
        for positions in ([], [True], [1.5], [-1], [101], [0, 5, 0]):
            for score in (choose_curtain_position, review_curtain_request, review_curtain_alternatives):
                with self.subTest(score=score.__name__, positions=positions), self.assertRaises(ValueError):
                    score(self.fail, "窗帘调到5%", {}, positions)

    def test_position_descriptions_are_exact_and_direction_independent(self):
        for percent, fraction in [(5, "二十分之一"), (25, "四分之一"), (50, "一半"), (75, "四分之三")]:
            self.assertIn(fraction, position_label(percent))
        for percent, units in [(5, "半成"), (50, "五成"), (75, "七成半"), (100, "十成")]:
            self.assertIn(units, position_label(percent).split("、"))
        self.assertEqual(position_label(37), "37%、百分之三十七")
        self.assertNotIn("全开", position_label(100))
        self.assertNotIn("关闭", position_label(0))

    def test_joint_choice_receives_raw_text_and_only_proposes_a_registered_position(self):
        obs = {"online": True, "calibrated": True, "position": 25, "target": 25}
        raw = "  请简要说明四分之三是什么意思。 "
        for chosen, expected in [(75, 75), (25, None), (60, None), (True, None), ("explain", None)]:
            with self.subTest(chosen=chosen):
                def choose(state, prompt, keys, *, require_full_input):
                    self.assertEqual(state["user_request"], raw)
                    self.assertTrue(require_full_input)
                    self.assertEqual(keys, ["unspecified", "defer", "explain", 75, 25])
                    self.assertIn("四分之三", prompt["options"][3])
                    return chosen, 40
                self.assertEqual(review_curtain_alternatives(choose, raw, obs, [25, 75], reverse=True),
                                 (expected, 40))
        for change in ({"calibrated": False}, {"online": False}, {"target": 75}):
            self.assertEqual(review_curtain_alternatives(lambda *a, **k: (75, 40), raw, {**obs, **change},
                                                         [25, 75]), (None, 40))

    def test_agreement_requires_the_same_position_in_both_orders(self):
        obs = {"online": True, "calibrated": True, "position": 25, "target": 25}
        for picks, result in [([50, 50], (50, 80)), ([75, 50], (None, 80)),
                              ([75, "explain"], (None, 80)), (["explain"], (None, 40))]:
            remaining = iter(picks)
            orders = []
            def choose(state, prompt, keys, *, require_full_input):
                orders.append(keys)
                return next(remaining), 40
            self.assertEqual(review_curtain_consensus(choose, "屋主原话", obs, iter([25, 50, 75])), result)
            self.assertEqual(len(orders), len(picks))
            if len(orders) == 2:
                self.assertEqual(orders[0], orders[1][::-1])



    def test_separate_questions_keep_raw_request_and_abstain(self):
        obs = {"online": True, "calibrated": True, "position": 25, "target": 25}
        for intent, value, state, expected in [
            ("read", 75, obs, None),
            ("move", None, obs, None),
            ("move", 75, obs, 75),
            ("move", 25, obs, None),
            ("move", 75, {**obs, "target": 75}, None),
            ("move", 75, {**obs, "online": False}, None),
            ("move", 75, {**obs, "calibrated": False}, None),
        ]:
            calls = []
            def choose(context, prompt, keys, *, require_full_input):
                self.assertTrue(require_full_input)
                self.assertEqual(context["user_request"], "窗帘停在四分之三的位置")
                selected = intent if not calls else value
                self.assertIn(selected, keys)
                self.assertEqual(len(prompt["options"]), len(keys))
                calls.append(selected)
                return selected, 20

            advice, elapsed = review_curtain_request(choose, "窗帘停在四分之三的位置", state, [25, 75])
            self.assertEqual(advice, expected)
            self.assertEqual(calls, [intent, value] if intent == "move" else [intent])
            self.assertEqual(elapsed, len(calls) * 20)


    def test_training_gold_tracks_option_order_and_unspecified_targets(self):
        obs = {"position": 25, "target": 25, "online": True, "calibrated": True}
        for reverse in (False, True):
            for intent, goal, expected in [
                ("move", 75, "目标开度是 75%"),
                ("move", None, "原话另有数值、相对变化或没有唯一明确终点"),
                ("read", None, "询问状态、方法、可行性或原因"),
            ]:
                rows = training_rows("屋主原话", obs, [25, 75], intent, goal, reverse=reverse)
                self.assertEqual(len(rows), 2 if intent == "move" else 1)
                self.assertTrue(all(json.loads(r["state"])["user_request"] == "屋主原话" for r in rows))
                question, = rows[-1]["questions"]
                self.assertEqual(question["options"][question["gold"]], expected)


if __name__ == "__main__":
    unittest.main()
