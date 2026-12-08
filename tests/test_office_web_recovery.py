"""Exercise the office runner using simulated Windows Task Scheduler and HTTP responses."""

import os
import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(os.name == "nt", "Windows office runner")
class OfficeWebRecoveryTests(unittest.TestCase):
    def test_recovery_starts_only_a_stopped_original_task(self):
        script = Path(__file__).resolve().parents[1] / "packaging/office-windows/restore-office-web.ps1"
        harness = r"""
$ErrorActionPreference = 'Stop'
function Test-Path { param($LiteralPath,$PathType) return $true }
function Get-ScheduledTask {
    param($TaskPath,$TaskName,$ErrorAction)
    if ($TaskPath -ne '\' -or $TaskName -ne 'MossWork-Office-Native-Web-0011') { throw 'Wrong task' }
    return [pscustomobject]@{State=$global:taskState;Settings=@{}}
}
function Get-ScheduledTaskInfo { param($InputObject) return @{LastTaskResult=0;LastRunTime=$null} }
function Get-NetTCPConnection {
    param($State,$ErrorAction)
    if ($global:listener) { [pscustomobject]@{LocalPort=18775;LocalAddress=$global:listener} }
}
function Invoke-RestMethod {
    param($Uri,$TimeoutSec)
    if ($Uri -ne 'http://127.0.0.1:18775/api/health/ready') { throw 'Wrong URL' }
    return @{ok=$true;checks=@{database=$global:databaseReady}}
}
function Start-ScheduledTask {
    param($InputObject)
    $global:starts++
    $global:taskState='Running'
    $global:listener='127.0.0.1'
}
function Run-Case($name,$taskState,$listener,$database,$inspect,$wantStarts,$expected,$shouldFail) {
    $global:starts=0
    $global:taskState=$taskState
    $global:listener=$listener
    $global:databaseReady=$database
    $failed=$false
    $receipt=@()
    try { $receipt = @(& $env:OFFICE_RECOVERY_TEST_SCRIPT -InspectOnly:$inspect -WaitSeconds 0) }
    catch { $failed=$true }
    if ($failed -ne $shouldFail -or $global:starts -ne $wantStarts) { throw "Unexpected recovery for $name" }
    if ($expected -and $receipt -notcontains $expected) { throw "Missing expected receipt for $name" }
}
Run-Case 'stopped'  Ready '' $true $false 1 'ORIGINAL_WEB_TASK_READY' $false
Run-Case 'inspect'  Ready '' $true $true  0 '' $false
Run-Case 'healthy'  Running '127.0.0.1' $true $false 0 'OFFICE_WEB_ALREADY_READY' $false
Run-Case 'running without listener' Running '' $true $false 0 '' $true
Run-Case 'foreign listener' Ready '127.0.0.1' $true $false 0 '' $true
Run-Case 'unexpected address' Running '0.0.0.0' $true $false 0 '' $true
Run-Case 'disabled' Disabled '' $true $false 0 '' $true
Run-Case 'database failure' Ready '' $false $false 1 '' $true
Run-Case 'invalid database flag' Running '127.0.0.1' 'false' $false 0 '' $true
'checked recovery scenarios'
"""
        for name in ("powershell", "pwsh"):
            exe = shutil.which(name)
            if not exe:
                continue
            with self.subTest(shell=name):
                result = subprocess.run(
                    [exe, "-NoProfile", "-NonInteractive", "-Command", harness],
                    capture_output=True,
                    text=True,
                    env={**os.environ, "OFFICE_RECOVERY_TEST_SCRIPT": str(script)},
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("checked recovery scenarios", result.stdout)
