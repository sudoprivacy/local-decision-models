import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_employee_brightness import evaluate
from compare_lamp_template_ablation import compare
from freeze_employee_brightness_cases import trials


class EmployeeBrightnessTests(unittest.TestCase):
    def setUp(self):
        self.room = {"observed_at": "test", "devices": [
            {"label": f"灯{i}", "product_type": 3, "display_name": name,
             "state": {"power": True, "brightness_percent": 60}}
            for i, name in enumerate(("灯廊1", "灯廊2", "墙角灯", "茶几灯"))
        ], "brightness_request": {"step_pp": 10, "amounts": []}}

    def test_old_archive_cannot_silently_supply_todays_quantities(self):
        with self.assertRaisesRegex(ValueError, "brightness_mentions"):
            compare(self.room, None, None, None)
        requests = []

        def submit(text, room):
            requests.append((text, room["brightness_request"]["amounts"]))
            return {"answer": {"executed": False, "observed_at": room["observed_at"],
                               "action": "clarify", "inference_ms": 0}}

        compare(self.room, submit, lambda *_: None, lambda *_: None, brightness_mentions=lambda text: [text])
        self.assertTrue(all(quantities == [raw] for raw, quantities in requests))
        self.assertEqual(self.room["brightness_request"]["amounts"], [])

    def test_selected_direction_alone_cannot_pass_exact_absolute_receipt(self):
        obs = {"room": {"brightness_request": {"step_pp": 10, "amounts": [{"literal": "六成", "value": 60}]}}}
        row = {"frame": {"system": "schema\n" + json.dumps(obs)}, "goal": 60, "action": "dim",
               "label": "灯0", "before": 80, "mode": "set"}
        base = {"action": "dim", "target": "灯0"}
        self.assertEqual(evaluate(row, base), (True, False))
        receipt = {"before": 80, "amount": 60, "goal": 60, "mode": "set", "literal": "六成"}
        self.assertEqual(evaluate(row, {**base, "room_brightness": receipt}), (True, True))
        for k, bad in (("before", 40), ("amount", 20), ("goal", 20), ("mode", "down_by"), ("literal", "60%")):
            self.assertEqual(evaluate(row, {**base, "room_brightness": {**receipt, k: bad}}), (True, False))

    def test_reference_states_and_holdouts_have_expected_denominators(self):
        suite = list(trials(self.room))
        self.assertEqual(len({(s, k) for s, k, *_ in suite}), 80)
        self.assertEqual(sum(s == "paired" for s, *_ in suite), 44)
        self.assertEqual(self.room["devices"][0]["state"]["brightness_percent"], 60)
