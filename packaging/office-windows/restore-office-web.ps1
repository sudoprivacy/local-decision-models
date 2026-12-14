param(
    [switch]$InspectOnly,
    [switch]$Continuous,
    [ValidateRange(0, 600)][int]$WaitSeconds = 420
)
$ErrorActionPreference = 'Stop'
$taskName = 'MossWork-Office-Native-Web-0011'
$port = 18775
$web = Join-Path $env:USERPROFILE 'mw0011\office-web'
if (-not (Test-Path -LiteralPath (Join-Path $web '.mosswork\office-lamp-binding.json') -PathType Leaf)) {
    throw 'Run this on the office web host under the original deployment user.'
}

function Get-OfficeListener {
    # An empty result is valid. Allow query/permission failures to surface.
    @(Get-NetTCPConnection -State Listen -ErrorAction Stop |
        Where-Object { $_.LocalPort -eq $port })
}

function Get-OfficeReady {
    try {
        $result = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/health/ready" -TimeoutSec 4
        return ($result.ok -is [bool] -and $result.ok -and
            $result.checks.database -is [bool] -and $result.checks.database)
    } catch {
        return $false
    }
}

$task = Get-ScheduledTask -TaskPath '\' -TaskName $taskName -ErrorAction Stop
$info = Get-ScheduledTaskInfo -InputObject $task
$listeners = @(Get-OfficeListener)
if ($listeners.Count -gt 1 -or ($listeners.Count -eq 1 -and $listeners[0].LocalAddress -ne '127.0.0.1')) {
    throw 'Unexpected listener on the office port. Inspect the owning process.'
}
$ready = $listeners.Count -eq 1 -and (Get-OfficeReady)
$before = [ordered]@{
    task = $taskName
    state = [string]$task.State
    last_run = $info.LastRunTime
    last_result = $info.LastTaskResult
    time_limit = $task.Settings.ExecutionTimeLimit
    restart_count = $task.Settings.RestartCount
    has_listener = $listeners.Count -eq 1
    database_ready = $ready
}
$before | ConvertTo-Json -Compress | Write-Output
if ($InspectOnly) { return }
if ($Continuous -and $task.Settings.ExecutionTimeLimit -ne 'PT0S') {
    $action = @($task.Actions)
    $python = Join-Path $env:USERPROFILE 'mw0011\runtime\python.exe'
    $launcher = Join-Path $web 'office-web.py'
    if ($action.Count -ne 1 -or $action[0].Execute.Trim('"') -ne $python -or
        $action[0].Arguments -notin @("-B $launcher serve", ('-B "{0}" serve' -f $launcher))) {
        throw 'The scheduled action does not match the native office web server.'
    }
    $settings = $task.Settings
    $settings.ExecutionTimeLimit = 'PT0S'
    Set-ScheduledTask -TaskPath '\' -TaskName $taskName -Settings $settings -ErrorAction Stop | Out-Null
    $task = Get-ScheduledTask -TaskPath '\' -TaskName $taskName -ErrorAction Stop
    if ($task.Settings.ExecutionTimeLimit -ne 'PT0S') {
        throw 'Task Scheduler did not retain continuous execution for the office web server.'
    }
    Write-Output 'ORIGINAL_WEB_TASK_CONTINUOUS'
}
if ($ready -and $task.State -eq 'Running') {
    Write-Output 'OFFICE_WEB_ALREADY_READY'
    return
}
if ($task.State -eq 'Ready' -and $listeners.Count -eq 0) {
    Start-ScheduledTask -InputObject $task
    Write-Output 'ORIGINAL_WEB_TASK_START_REQUESTED'
} elseif ($task.State -ne 'Running') {
    throw 'Task and listener state do not permit starting the original web task.'
}

$deadline = [DateTime]::UtcNow.AddSeconds($WaitSeconds)
do {
    $current = Get-ScheduledTask -TaskPath '\' -TaskName $taskName -ErrorAction Stop
    $listeners = @(Get-OfficeListener)
    if ($current.State -eq 'Running' -and $listeners.Count -eq 1 -and
        $listeners[0].LocalAddress -eq '127.0.0.1' -and (Get-OfficeReady)) {
        Write-Output 'ORIGINAL_WEB_TASK_READY'
        return
    }
    if ([DateTime]::UtcNow -lt $deadline) { Start-Sleep -Seconds 2 }
} while ([DateTime]::UtcNow -lt $deadline)
throw 'Office web did not reach database readiness. Inspect the task result and application log before another start.'
