"""Inspect or repair the existing, single-instance office web relay on Windows.

Default to validation. For a reviewed definition, pass --apply SHA256 from
inspection. Use --remove SHA256 with the *current* digest to undo just the
added time trigger. No new task, credentials, SSH flags or privileges.
"""

import argparse
import hashlib
import json
import subprocess
from xml.etree import ElementTree as ET

TASK = "MossWork-OfficeWeb-DGX"
RECOVERY = "MossWorkWebRecovery"
FORWARD = "127.0.0.1:28775:127.0.0.1:18775"


def check(xml):
    root = ET.fromstring(xml)
    for elem in root.iter():
        elem.tag = elem.tag.split("}")[-1]
    actions = root.findall("Actions/*")
    if len(actions) != 1 or actions[0].tag != "Exec":
        raise ValueError("Expected one relay action")
    command = actions[0].findtext("Command") or ""
    args = (actions[0].findtext("Arguments") or "").split()
    options = {"StrictHostKeyChecking=yes", "BatchMode=yes", "IdentitiesOnly=yes",
               "HostKeyAlias=mosswork-web-dgx", "ExitOnForwardFailure=yes"}
    if (command.replace("\\", "/").split("/")[-1].lower() != "ssh.exe"
            or not options.issubset(args) or args.count("-R") != 1
            or args[args.index("-R")+1:][:1] != [FORWARD]
            or not args[-1].startswith("mosswork-web-relay@")):
        raise ValueError("Unexpected SSH forward or host policy")
    if (root.findtext("Settings/MultipleInstancesPolicy") != "IgnoreNew"
            or root.findtext("Settings/ExecutionTimeLimit") != "PT0S"
            or root.findtext("Principals/Principal/LogonType") != "InteractiveToken"
            or root.findtext("Principals/Principal/RunLevel", "LeastPrivilege") != "LeastPrivilege"
            or root.findtext("Settings/Enabled", "true") != "true"):
        raise ValueError("Unexpected task identity, lifecycle or instance policy")
    triggers = root.findall("Triggers/*")
    if sum(t.tag == "LogonTrigger" for t in triggers) != 1:
        raise ValueError("Expected a logon trigger")
    if len(triggers) == 1:
        return False
    extra = [t for t in triggers if t.tag == "TimeTrigger" and t.get("id") == RECOVERY]
    if (len(triggers) != 2 or len(extra) != 1 or extra[0].findtext("Enabled", "true") != "true"
            or extra[0].findtext("Repetition/Interval") != "PT2M"
            or extra[0].findtext("Repetition/StopAtDurationEnd", "false") != "false"
            or extra[0].find("Repetition/Duration") is not None or extra[0].find("EndBoundary") is not None):
        raise ValueError("Unrecognized relay trigger")
    return True


def fingerprint(xml):
    return hashlib.sha256(xml.encode("utf-16-le")).hexdigest()


def run(command):
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        timeout=25, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode("mbcs", errors="replace")[:600])
    return proc.stdout.decode("utf-8-sig").strip()


CONNECT = r"""
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
$service=New-Object -ComObject Schedule.Service
$service.Connect()
$folder=$service.GetFolder('\')
$name='MossWork-OfficeWeb-DGX'
$job=$folder.GetTask($name)
"""


def inspect():
    data = json.loads(run(CONNECT + r"""
[pscustomobject]@{
    xml=$job.Xml; running=$job.GetInstances(0).Count
    state=[int]$job.State; enabled=$job.Enabled
    next=$job.NextRunTime.ToString('s')
} | ConvertTo-Json -Compress
"""))
    if not data["enabled"] or data["running"] > 1 or data["state"] not in (3, 4):
        raise ValueError("Unexpected task state")
    xml = data.pop("xml")
    return xml, dict(data, digest=fingerprint(xml), recovery=check(xml))


def modify(xml, digest, *, remove=False, validate=False):
    if not digest or digest != fingerprint(xml):
        raise ValueError("Task changed since inspection")
    if check(xml) != remove:
        return "unchanged"
    action = r"""
$t=$def.Triggers.Create(1)
$t.Id='MossWorkWebRecovery'
$t.StartBoundary=(Get-Date).AddMinutes(2).ToString('s')
$t.Repetition.Interval='PT2M'
$t.Repetition.StopAtDurationEnd=$false
""" if not remove else r"""
$def.Triggers.Remove('MossWorkWebRecovery')
"""
    command = CONNECT + r"""
$xml=$job.Xml
function Get-RelayDigest([string]$value) {
    $sha=[Security.Cryptography.SHA256]::Create()
    try {
        $hash=$sha.ComputeHash([Text.Encoding]::Unicode.GetBytes($value))
        return [BitConverter]::ToString($hash).Replace('-','').ToLowerInvariant()
    } finally { $sha.Dispose() }
}
if ((Get-RelayDigest $xml) -ne 'DIGEST') {throw 'Definition changed'}
$def=$job.Definition
if (-not $job.Enabled -or $def.Principal.LogonType -ne 3 -or
    $def.Settings.MultipleInstances -ne 2) {throw 'Wrong relay policy'}
""" + action + r"""
$uid=$def.Principal.UserId
# TASK_VALIDATE_ONLY never registers or starts a task.
$null=$folder.RegisterTaskDefinition($name,$def,1,$uid,$null,3,$null)
"""
    if not validate:
        command += r"""
$dir=Join-Path $env:LOCALAPPDATA 'LocalDecisionModels\OfficeWebRelay'
$null=[IO.Directory]::CreateDirectory($dir)
$file=Join-Path $dir 'DIGEST.xml'
if (-not [IO.File]::Exists($file)) {
    [IO.File]::WriteAllText($file,$xml,[Text.Encoding]::Unicode)
}
if ((Get-RelayDigest ([IO.File]::ReadAllText($file))) -ne 'DIGEST' -or
    $folder.GetTask($name).Xml -cne $xml) {throw 'Backup or live relay changed'}
# TASK_UPDATE | TASK_DONT_ADD_PRINCIPAL_ACE. No task creation or manual restart.
$null=$folder.RegisterTaskDefinition($name,$def,20,$uid,$null,3,$null)
"""
    run(command.replace("DIGEST", digest))
    return "validated" if validate else "updated"


def reconcile(digest=None, *, remove=False):
    xml, before = inspect()
    if digest is None:
        return dict(before=before, result=modify(xml, before["digest"], validate=True))
    result = modify(xml, digest, remove=remove)
    saved, after = inspect()
    for section in ("Actions", "Principals", "Settings", "Triggers/LogonTrigger"):
        def snapshot(source):
            body = ET.fromstring(source)
            for node in body.iter():
                node.tag = node.tag.split("}")[-1]
            return ET.tostring(body.find(section)).strip()
        if snapshot(xml) != snapshot(saved):
            raise RuntimeError("Inspect updated relay section: " + section)
    if after["recovery"] == remove:
        raise RuntimeError("Scheduler did not retain requested relay policy")
    return dict(before=before, result=result, after=after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", metavar="SHA256")
    mode.add_argument("--remove", metavar="SHA256")
    options = parser.parse_args()
    print(json.dumps(reconcile(options.apply or options.remove, remove=options.remove is not None)))
