param([ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$')][string]$SshHost = 'dgx-office')
$ErrorActionPreference = 'Stop'
$taskName = 'LDM-Office-MossWork-Browser'
$root = Join-Path $env:LOCALAPPDATA 'LocalDecisionModels\OfficeGateway'
$source = Join-Path $PSScriptRoot 'open_office_browser.py'
$entry = Join-Path $root 'open_office_browser.py'
$python = (Get-Command pythonw.exe -CommandType Application | Select-Object -First 1).Source
$owner = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$arguments = '"{0}" --ssh-host {1} --serve' -f $entry, $SshHost
$task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($task -and ($task.Actions.Count -ne 1 -or $task.Actions[0].Execute -ne $python -or $task.Actions[0].Arguments -ne $arguments)) {
    throw 'The existing browser task uses a different command. Its configuration was preserved.'
}
[void][IO.Directory]::CreateDirectory($root)
if ($source -ne $entry) {
    $staged = Join-Path $root ('browser-' + [guid]::NewGuid().ToString('N') + '.tmp')
    try {
        Copy-Item -LiteralPath $source -Destination $staged
        if (Test-Path -LiteralPath $entry) {
            [IO.File]::Replace($staged, $entry, [NullString]::Value)
        } else {
            [IO.File]::Move($staged, $entry)
        }
    } finally {
        if (Test-Path -LiteralPath $staged) { [IO.File]::Delete($staged) }
    }
}
if (!$task) {
    $principal = New-ScheduledTaskPrincipal -UserId $owner -LogonType Interactive -RunLevel Limited
    $action = New-ScheduledTaskAction -Execute $python -Argument $arguments
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $owner
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description 'Maintain the office MossWork web connection on this Windows user''s loopback interface.' | Out-Null
}
Start-ScheduledTask -TaskName $taskName
Write-Output 'Started the office browser connection for the current Windows user.'
