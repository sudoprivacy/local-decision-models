"""Only local synthetic bindings. No employee login or field endpoint needed."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def load_file(relative):
    path = Path(__file__).resolve().parents[1] / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


configure = load_file("scripts/configure_named_power_review.py").configure
native = load_file("plugins/office-lamp/native_review.py")


class NamedReviewInstallTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        conf = self.home / ".mosswork"
        conf.mkdir()
        self.binding = conf / "office-lamp-binding.json"
        self.policy = dict(actor="synthetic", thread="fixture", room_lamp_control=True,
                           room_named_lamp_control=True, scene_booking={"mentor_model": "test"},
                           service_key="secret-never-copied")
        self.original = native.encode(self.policy)
        self.binding.write_bytes(self.original)
        self.marker = conf / native.DAILY_FILE
        self.enterContext(patch.dict(os.environ, {"MOSSWORK_LAMP_BINDING": str(self.binding)}))
        self.site = SimpleNamespace(
            _baseline_enabled=lambda policy: True,
            absolute_binding=lambda p, obs, d: (d["label"] * 64, dict(name=d["display_name"], power=False)),
        )
        self.room = dict(absolute_lamp_power=True, observed_at=datetime.now(timezone.utc).isoformat(),
                         devices=[dict(label=str(i), display_name="灯"+str(i), product_type=3, online=True,
                                       state=dict(power=False, brightness_percent=50, color_temperature_kelvin=3000))
                                  for i in range(4)])

    def change(self, mode, expected=None, apply=True):
        return configure(self.home, native, self.site, self.policy, self.room, mode, expected=expected, apply=apply)

    def test_preview_then_review_and_exact_rollback(self):
        self.change("preview", apply=False)
        self.assertFalse(self.marker.exists())
        with self.assertRaises(ValueError):
            self.change("review")
        preview = self.change("preview")
        self.assertEqual(hashlib.sha256(self.marker.read_bytes()).hexdigest(), preview)
        self.assertEqual(native.daily_profile(self.policy)["mode"], "preview")
        for bad in (None, "0"*64):
            with self.assertRaises(ValueError):
                self.change("review", bad)
        live = self.change("review", preview)
        self.assertNotEqual(live, preview)
        self.assertEqual(native.daily_profile(self.policy)["mode"], "review")
        self.assertNotIn(b"secret-never-copied", self.marker.read_bytes())
        with self.assertRaises(ValueError):
            self.change("disable", preview)
        self.assertTrue(self.marker.exists())
        self.change("disable", live)
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.binding.read_bytes(), self.original)

    def test_changed_site_needs_new_preview(self):
        preview = self.change("preview")
        before = self.marker.read_bytes()
        for tweaks in (dict(label="4"), dict(online=False), dict(label="1"), dict(display_name="其他灯")):
            with patch.dict(self.room["devices"][0], tweaks), self.assertRaises(ValueError):
                self.change("review", preview)
        with patch.object(self.site, "_baseline_enabled", return_value=False), self.assertRaises(ValueError):
            self.change("review", preview)
        self.binding.write_text(json.dumps(self.policy | {"thread":"changed"}))
        with self.assertRaises(ValueError):
            self.change("review", preview)
        self.assertEqual(before, self.marker.read_bytes())

    def test_cannot_mix_temporary_and_regular_profiles(self):
        self.marker.with_name("office-native-review.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.change("preview")
        self.assertFalse(self.marker.exists())
