from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_lamp_property_goal import review_open_kelvin, select_immediate_lamp_goals, verify_complete_lamp_goal


class Votes:
    def __init__(self, answers=("on", 4000, "on", 4000)):
        self.answers = answers
        self.specs = []

    def option_votes(self, specs, adapter):
        self.specs = specs
        for spec, answer in zip(specs, self.answers, strict=True):
            assert answer in spec[2]
        return iter(self.answers), 42


class LampPropertyGoalTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(label="lamp-2", display_name="阅读灯", product_type=3, online=True,
                        state={"power": False, "color_temperature_kelvin": 4000})
        self.room = dict(observed_at="now", devices=[self.row, dict(label="lamp-1", display_name="台灯")])
        self.prior = dict(mode="advice", model="home-decision-9b", executed=False, target="lamp-2",
                          action="keep", observed_at="now", inference_ms=200)

    def call(self, scorer, text="把阅读灯打开并设到４０００Ｋ"):
        return review_open_kelvin(scorer, text, self.room, self.prior, [2700, 4000, 5000])

    def test_joint_target_and_goal_vote_keeps_literal_and_addresses_same_lamp(self):
        self.room["devices"][1]["product_type"] = 13
        raw = "  设到４３８０Ｋ，阅读灯现在也要亮着。 "
        scorer = Votes(("lamp-2", "both", "lamp-2", "both"))
        result, cost = select_immediate_lamp_goals(scorer, raw, self.room, {"lamp-2": "device_range"})
        self.assertEqual(cost, 42)
        self.assertEqual(result["target"], "lamp-2")
        self.assertEqual(result["room_kelvin"], {"goal": 4380, "before": 4000, "literal": "４３８０Ｋ"})
        self.assertEqual(result["room_power_confirmation"], {"target": "lamp-2", "before": False, "action": "turn_on"})
        for state, _, _ in scorer.specs:
            self.assertEqual(state["员工原话"], raw)
            self.assertEqual(state["房间设备"], ["阅读灯", "台灯"])
        self.assertEqual(list(scorer.specs[0][2]), list(reversed(scorer.specs[2][2])))
        self.assertEqual(list(scorer.specs[1][2]), list(reversed(scorer.specs[3][2])))
        self.row["state"]["power"] = True
        result, _ = select_immediate_lamp_goals(scorer, raw, self.room, {"lamp-2": [4380]})
        self.assertNotIn("room_power_confirmation", result)
        for votes in (("lamp-2", "both", None, "both"), ("lamp-2", "both", "lamp-2", "temperature")):
            self.assertEqual(select_immediate_lamp_goals(Votes(votes), raw, self.room, {"lamp-2": [4380]}), (None, 42))
        self.assertEqual(select_immediate_lamp_goals(scorer, raw, self.room, {"lamp-2": [4000]}), (None, 0))
        self.assertEqual(select_immediate_lamp_goals(scorer, "4000K或4380K", self.room, {"lamp-2": [4000]}), (None, 0))

    def test_equal_temperature_keeps_the_separate_power_goal(self):
        scorer = Votes()
        result, cost = self.call(scorer)
        self.assertEqual(cost, 42)
        self.assertEqual(result["room_kelvin"], {"before": 4000, "goal": 4000, "literal": "４０００Ｋ"})
        self.assertEqual(result["room_power_confirmation"], dict(target="lamp-2", before=False, action="turn_on"))
        self.assertIs(result["executed"], False)
        self.assertEqual(scorer.specs[0][0]["员工原话"], "把阅读灯打开并设到４０００Ｋ")
        self.assertEqual(scorer.specs[0][0]["房间其他设备"], ["台灯"])
        self.assertEqual(list(scorer.specs[0][2]), list(reversed(scorer.specs[2][2])))
        self.assertNotIn("room_kelvin", self.prior)

    def test_plan_review_checks_completeness_and_explicit_direction_against_the_observation(self):
        raw = "把阅读灯打开，色温降到4380K"
        advice = dict(target="lamp-2", room_kelvin={"before": 4000, "goal": 4380})
        for votes, expected in [
            (("complete", "complete", "set", "raise"), True),
            (("complete", "missing", "set", "set"), False),
            (("complete", "complete", "lower", "set"), False),
            (("complete", "complete", "delta", "delta"), False),
        ]:
            scorer = Votes(votes)
            self.assertEqual(verify_complete_lamp_goal(scorer, raw, self.room, advice), (expected, 42))
            self.assertEqual(scorer.specs[0][0]["员工完整原话"], raw)
            self.assertEqual(scorer.specs[0][0]["操作前"]["色温K"], 4000)
            self.assertEqual(list(scorer.specs[0][2]), list(reversed(scorer.specs[1][2])))

    def test_already_on_does_not_propose_another_power_write(self):
        self.row["state"]["power"] = True
        self.row["state"]["color_temperature_kelvin"] = 2700
        self.prior["action"] = "cooler"
        result, _ = self.call(Votes())
        self.assertNotIn("room_power_confirmation", result)
        self.assertEqual(result["room_kelvin"]["before"], 2700)

    def test_device_range_uses_the_literal_and_exact_reading_in_the_options(self):
        self.prior["action"] = "cooler"
        for catalog in ("device_range", list(range(4000, 4501, 10))):
            with self.subTest(catalog_type=type(catalog).__name__):
                scorer = Votes(("on", 4380, "on", 4380))
                result, _ = review_open_kelvin(scorer, "将阅读灯打开并设成4380K", self.room, self.prior, catalog)
                self.assertEqual(result["room_kelvin"]["goal"], 4380)
                options = scorer.specs[1][0]["本题可设的色温K"]
                self.assertIn(4000, options)
                self.assertIn(4380, options)
                self.assertLessEqual(len(options), 7)

    def test_both_orders_whole_scope_and_literal_must_support_the_goal(self):
        for answers in (("same", 4000, "on", 4000), ("outside", 4000, "outside", 4000),
                        ("off", 4000, "off", 4000), ("on", "same", "on", "same")):
            with self.subTest(answers=answers):
                self.assertEqual(self.call(Votes(answers)), (None, 42))
        for text, cost in (("调到 5000K 再开", 42), ("4000K 或 5000K", 0), ("调到 14000K", 0)):
            with self.subTest(text=text):
                self.assertEqual(self.call(Votes(), text), (None, cost))
        self.prior["action"] = "warmer"
        self.assertEqual(self.call(Votes()), (None, 42))

    def test_existing_proof_and_stale_or_missing_target_do_not_get_rescored(self):
        for change in ({"room_brightness": {}}, {"observed_at": "yesterday"}, {"target": "unknown"},
                       {"steps": []}, {"action": "read"}):
            with self.subTest(change=change):
                scorer = Votes()
                advice, cost = review_open_kelvin(scorer, "阅读灯 4000K", self.room, self.prior | change, [4000])
                self.assertIsNone(advice)
                self.assertEqual((cost, scorer.specs), (0, []))

    def test_only_an_explicitly_enabled_single_target_clarification_can_be_completed(self):
        self.prior["action"] = "clarify"
        self.assertEqual(self.call(Votes()), (None, 0))
        self.row["state"]["color_temperature_kelvin"] = 5000
        def review():
            return review_open_kelvin(Votes(), "打开阅读灯并设成4000K", self.room, self.prior, [4000],
                                      review_named_clarification=True)
        result, cost = review()
        self.assertEqual((result["action"], cost), ("warmer", 42))
        self.prior["power_confirmation_required"] = True
        self.assertEqual(review(), (None, 0))
        del self.prior["power_confirmation_required"]
        self.prior["target"] = "clarify"
        self.assertEqual(review(), (None, 0))
