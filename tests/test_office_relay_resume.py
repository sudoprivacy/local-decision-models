"""Check relay updates without registering any local scheduled task."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

script = Path(__file__).resolve().parents[1] / "packaging/office-windows/office_web_recovery.py"
spec = importlib.util.spec_from_file_location("relay_recovery", script)
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)

BASE = r"""<Task xmlns="urn:example">
<Triggers><LogonTrigger/></Triggers>
<Principals><Principal><LogonType>InteractiveToken</LogonType></Principal></Principals>
<Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
<ExecutionTimeLimit>PT0S</ExecutionTimeLimit></Settings>
<Actions><Exec><Command>C:\Windows\System32\OpenSSH\ssh.exe</Command>
<Arguments>-nNT -o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes
-o HostKeyAlias=mosswork-web-dgx -o ExitOnForwardFailure=yes -R 127.0.0.1:28775:127.0.0.1:18775 mosswork-web-relay@example.invalid</Arguments></Exec></Actions>
</Task>"""
TRIGGER = """<TimeTrigger id="MossWorkWebRecovery"><Repetition>
<Interval>PT2M</Interval></Repetition><StartBoundary>2026-12-18T09:42:00</StartBoundary></TimeTrigger>"""
ADDED = BASE.replace("</Triggers>", TRIGGER + "</Triggers>")


@pytest.mark.parametrize("old,new", [
    ("IgnoreNew", "Parallel"), ("PT0S", "PT72H"), ("InteractiveToken", "Password"),
    ("LogonTrigger", "BootTrigger"), ("18775", "18770"), ("127.0.0.1", "0.0.0.0"),
    ("BatchMode=yes", "BatchMode=no"), ("StrictHostKeyChecking=yes", "StrictHostKeyChecking=no"),
    ("ssh.exe", "other.exe"), ("</Actions>", "<Exec/></Actions>"),
    ("mosswork-web-relay@", "other@"), ("-R ", "-R extra -R "),
    ("</Settings>", "<Enabled>false</Enabled></Settings>"),
    ("</Principal>", "<RunLevel>HighestAvailable</RunLevel></Principal>"),
])
def test_rejects_unrelated_task(old, new):
    with pytest.raises(ValueError):
        relay.check(BASE.replace(old, new))


@pytest.mark.parametrize("old,new", [
    ("PT2M", "PT5M"), ("MossWorkWebRecovery", "Other"),
    ("</Triggers>", "<BootTrigger/></Triggers>"),
    ("</Repetition>", "<Duration>PT1H</Duration></Repetition>"),
    ("</TimeTrigger>", "<EndBoundary>2026-12-19T00:00:00</EndBoundary></TimeTrigger>"),
])
def test_does_not_overwrite_other_recovery(old, new):
    with pytest.raises(ValueError):
        relay.check(ADDED.replace(old, new))


def test_default_is_validation_with_no_task_or_file_writes():
    with patch.object(relay, "run") as call:
        assert relay.modify(BASE, relay.fingerprint(BASE), validate=True) == "validated"
    source = call.call_args.args[0]
    assert "RegisterTaskDefinition($name,$def,1," in source
    assert "WriteAllText" not in source and "RegisterTaskDefinition($name,$def,20," not in source


def test_update_is_pinned_and_idempotent_in_both_directions():
    with patch.object(relay, "run") as call:
        with pytest.raises(ValueError):
            relay.modify(BASE, relay.fingerprint(ADDED))
        assert relay.modify(ADDED, relay.fingerprint(ADDED)) == "unchanged"
        assert relay.modify(BASE, relay.fingerprint(BASE), remove=True) == "unchanged"
        call.assert_not_called()
        for before, remove in ((BASE, False), (ADDED, True)):
            assert relay.modify(before, relay.fingerprint(before), remove=remove) == "updated"
            source = call.call_args.args[0]
            assert relay.fingerprint(before) in source
            assert "WriteAllText" in source and "RegisterTaskDefinition($name,$def,20," in source
            assert ("Triggers.Create(1)" in source) != remove
            assert ("Triggers.Remove(" in source) == remove
            assert ".Run(" not in source and ".Stop(" not in source


def test_audit_detects_unexpected_settings_change():
    changed = ADDED.replace("</Settings>", "<SomeOtherSetting/></Settings>")
    with patch.object(relay, "run"), patch.object(relay, "inspect", side_effect=[
            (BASE, {"recovery": False}), (changed, {"recovery": True})]):
        with pytest.raises(RuntimeError, match="Settings"):
            relay.reconcile(relay.fingerprint(BASE))
