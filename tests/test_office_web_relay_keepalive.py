import base64
import hashlib
import importlib.util
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(os.name == "posix", "DGX SSH installer runs on Linux")
class WebRelayUpgradeTests(unittest.TestCase):
    def test_existing_web_relay_upgrade_retry_and_config_rollback(self):
        path = Path(__file__).resolve().parents[1] / "packaging/office-windows/install-dgx-web-forward.py"
        spec = importlib.util.spec_from_file_location("web_forward", path)
        relay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(relay)
        data = struct.pack(">I", 11) + b"ssh-ed25519" + struct.pack(">I", 32) + b"x" * 32
        key = "ssh-ed25519 " + base64.b64encode(data).decode()
        fingerprint = "SHA256:" + base64.b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config, keys = tmp / "relay.conf", tmp / "relay.pub"
        self.enterContext(patch.multiple(relay, DROPIN=config, KEYS=keys))
        self.enterContext(patch.object(relay.os, "geteuid", return_value=0))
        account = self.enterContext(patch.object(relay.pwd, "getpwnam", side_effect=KeyError))
        commands = self.enterContext(patch.object(relay.subprocess, "run"))

        def effective(user, _address):
            if user != relay.USER:
                return "admin settings"
            return "\n".join(line.strip().lower().replace(str(keys).lower(), str(keys))
                             for line in config.read_text().splitlines())

        self.enterContext(patch.object(relay, "effective", side_effect=effective))
        args = (key, fingerprint, "192.0.2.1")
        relay.install(*args)
        new = config.read_bytes()
        old = new.replace(relay.KEEPALIVES.encode(), b"")
        self.assertNotEqual(new, old)
        original_key = keys.read_bytes()
        account.side_effect = None
        account.return_value = SimpleNamespace(pw_shell="/usr/sbin/nologin")

        config.write_bytes(old)
        commands.side_effect = [subprocess.CalledProcessError(1, "sshd -t"), None, None]
        with self.assertRaises(subprocess.CalledProcessError):
            relay.install(*args)
        self.assertEqual(config.read_bytes(), old)
        commands.side_effect = None
        relay.install(*args)
        self.assertEqual(config.read_bytes(), new)
        relay.install(*args)
        self.assertEqual(keys.read_bytes(), original_key)

        edited = old + b"# local edits\n"
        config.write_bytes(edited)
        commands.reset_mock()
        with self.assertRaisesRegex(ValueError, "Review existing configuration"):
            relay.install(*args)
        self.assertEqual(config.read_bytes(), edited)
        commands.assert_not_called()
