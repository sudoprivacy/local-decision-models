import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_curtain_position_review import choose_curtain_position, review_curtain_request


class CurtainPositionReviewTests(unittest.TestCase):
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
            for score in (choose_curtain_position, review_curtain_request):
                with self.subTest(score=score.__name__, positions=positions), self.assertRaises(ValueError):
                    score(self.fail, "窗帘调到5%", {}, positions)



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


if __name__ == "__main__":
    unittest.main()
