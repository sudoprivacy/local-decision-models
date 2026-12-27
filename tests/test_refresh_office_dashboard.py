"""Synthetic releases only. No on-site data, credentials, or network calls."""

import hashlib
import runpy
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

refresh = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/refresh_office_dashboard.py"))["refresh"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


class DashboardUpdate(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.conf = self.home / ".mosswork"
        self.conf.mkdir()
        self.install = self.home / "state" / "plugins" / "office-lamp"
        self.install.mkdir(parents=True)
        self.binding = self.conf / "office-lamp-binding.json"
        self.binding.write_bytes(b'{"actor":"fixture","thread":"one"}')
        self.key = digest(self.binding.read_bytes()).encode()
        self.identity = self.conf / "office-lamp-identity.txt"
        self.identity.write_bytes(b"udp-v1 " + self.key)
        self.marker = self.conf / "office-lamp-dashboard.txt"
        self.args = [self.home]
        self.expected = []
        for label in ("previous", "current"):
            manifest = f"id: office-lamp\nversion: {label}\n".encode()
            path = self.home / f"{label}.zip"
            with ZipFile(path, "w") as z:
                z.writestr("plugin.yaml", manifest)
                z.writestr("main.py", label)
            (self.install / "plugin.yaml").write_bytes(manifest)
            (self.install / "main.py").write_text(label)
            self.expected.append(b"dashboard-v1 " + digest(manifest + b"\0" + self.key).encode())
            self.args.extend([path, digest(path.read_bytes())])
        self.marker.write_bytes(self.expected[0])

    def test_verify_first_then_refresh_once(self):
        self.assertEqual(refresh(*self.args), "ready")
        self.assertEqual(self.marker.read_bytes(), self.expected[0])
        self.assertEqual(refresh(*self.args, apply=True), "updated")
        self.assertEqual(self.marker.read_bytes(), self.expected[1])
        self.assertEqual(refresh(*self.args, apply=True), "current")
        self.assertEqual(digest(self.binding.read_bytes()).encode(), self.key)

    def test_missing_or_mismatched_dashboard_cannot_be_enrolled(self):
        self.marker.unlink()
        with self.assertRaises(ValueError):
            refresh(*self.args, apply=True)
        self.assertFalse(self.marker.exists())
        self.marker.write_bytes(b"unknown")
        with self.assertRaises(ValueError):
            refresh(*self.args, apply=True)
        self.assertEqual(self.marker.read_bytes(), b"unknown")

    def test_refuse_trial_or_changed_artifacts(self):
        for file in (self.conf / "office-native-review.json", self.conf / "office-lamp-history-read.txt",
                     self.conf / "office-lamp-advice.txt", self.binding, self.identity,
                     self.install / "main.py", self.args[1], self.args[3]):
            with self.subTest(file=file):
                original = file.read_bytes() if file.exists() else None
                file.write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    refresh(*self.args, apply=True)
                self.assertEqual(self.marker.read_bytes(), self.expected[0])
                if original is None:
                    file.unlink()
                else:
                    file.write_bytes(original)
