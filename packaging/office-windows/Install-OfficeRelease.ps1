[CmdletBinding()]
param([switch]$VerifyOnly)
$ErrorActionPreference = 'Stop'

$msiName = 'MossWork-Office-Gateway-0.3.41-x64.msi'
$zipName = 'office-lamp-0.8.12.zip'
$expected = @{
    'restore-office-web.ps1' = '10c71f49aaf0cfdb3739542f38c67d75c4c26edd960baedaebaa642d25ebabd6'
    $msiName = 'ae56bce9786f5c994f95b6e2c96b985b0e6257bcb010761c2a7304c29cf94585'
    $zipName = 'c6a6ebb1cbb5b627ad2804f12585eb0dd90caf9b547f7ec76369013bfde637c7'
}
function Get-ReleaseDigest([string]$FilePath) {
    $algorithm = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($FilePath)
    try {
        return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-', '')
    } finally {
        $stream.Dispose()
        $algorithm.Dispose()
    }
}
foreach ($file in $expected.Keys) {
    $path = Join-Path $PSScriptRoot $file
    if ((Get-ReleaseDigest $path) -ne $expected[$file]) {
        throw "Release verification failed for $file."
    }
}
if ($VerifyOnly) {
    Write-Output 'OFFLINE_RELEASE_DIGESTS_VERIFIED'
    return
}

$officeRuntime = Join-Path $env:LOCALAPPDATA 'LocalDecisionModels/OfficeGateway'
$officeApp = Join-Path $env:LOCALAPPDATA 'MossWork Office Gateway'
$deployment = Join-Path $env:USERPROFILE 'mw0011'
$web = Join-Path $deployment 'office-web'
$python = Join-Path $deployment 'runtime/python.exe'
$launcher = Join-Path $deployment 'launch.py'
$env:MOSSWORK_HOME = Join-Path $web 'state'
$installed = Join-Path $env:MOSSWORK_HOME 'plugins/office-lamp'
$currentProfile = (Get-Content -Raw -LiteralPath (Join-Path $officeRuntime 'enrolled.json') | ConvertFrom-Json).profile
$required = @(
    $currentProfile, $python, $launcher,
    (Join-Path $web '.mosswork/office-lamp-binding.json'),
    (Join-Path $installed 'plugin.yaml')
)
foreach ($p in $required) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { throw 'Original office deployment not found.' }
}
& (Join-Path $PSScriptRoot 'restore-office-web.ps1')
$taskName = 'MossWork-Office-Native-Web-0011'
$oldPid = (Get-NetTCPConnection -LocalPort 18775 -State Listen -ErrorAction Stop).OwningProcess
if (-not $oldPid -or (Get-ScheduledTask -TaskName $taskName).State -ne 'Running') {
    throw 'Original office web service not running. Check the existing task.'
}
$work = Join-Path $officeRuntime ('release-041-0812-' + [guid]::NewGuid().ToString('N'))
New-Item -Path $work -ItemType Directory -ErrorAction Stop | Out-Null
$archive = Join-Path $PSScriptRoot $zipName
$src = Join-Path $work 'candidate'
Expand-Archive -LiteralPath $archive -DestinationPath $src
Copy-Item -LiteralPath $installed -Destination (Join-Path $work 'prior-plugin') -Recurse
$msi = Join-Path $PSScriptRoot $msiName
$installLog = Join-Path $work 'install.log'
$msiArguments = '/i "{0}" PROFILEPATH="{1}" /qn /norestart /L*v "{2}"' -f $msi, $currentProfile, $installLog
$msiResult = Start-Process msiexec.exe -ArgumentList $msiArguments -Wait -PassThru -WindowStyle Hidden
if ($msiResult.ExitCode -ne 0) { throw "MSI exit $($msiResult.ExitCode). See $installLog." }
if ((Get-ReleaseDigest (Join-Path $officeApp 'scripts/site_lamp_status.py')) -ne
    'D96C2940A898977E2016F5F286B873F0CE417E72641C2C0D751685D5E3506DBA') {
    throw 'Installed status service differs from the 0.3.41 release.'
}
if ((Get-ReleaseDigest (Join-Path $officeApp 'scripts/site_lamp_turn.py')) -ne
    'D9F789279EA793C0FF9EE12FA591FD49D49010FA330B3A7AF0158A130F089D93') {
    throw 'Installed turn service differs from the 0.3.41 release.'
}
Write-Output 'GATEWAY_INSTALL_VERIFIED'
& $python $launcher plugin install $src --force
if ($LASTEXITCODE -ne 0) { throw 'Office plugin installation failed.' }
foreach ($file in @('main.py','room_batch.py','lamp_score_receipt.py','plugin.yaml')) {
    if ((Get-ReleaseDigest (Join-Path $installed $file)) -ne
        (Get-ReleaseDigest (Join-Path $src $file))) {
        throw "Installed plugin file did not match the release: $file"
    }
}
Write-Output 'PLUGIN_FILES_VERIFIED'
Stop-ScheduledTask -TaskName $taskName
$drain = (Get-Date).AddSeconds(15)
while ((Get-Date) -lt $drain -and (Get-NetTCPConnection -LocalPort 18775 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Sleep -Milliseconds 500
}
if (Get-NetTCPConnection -LocalPort 18775 -State Listen -ErrorAction SilentlyContinue) {
    throw 'Original listener still visible. Check the original task before retrying.'
}
Start-ScheduledTask -TaskName $taskName
$origin = 'http://127.0.0.1:18775'
$deadline = (Get-Date).AddMinutes(7)
$ready = $false
while ((Get-Date) -lt $deadline) {
    try {
        $r = Invoke-RestMethod -TimeoutSec 4 -Uri "$origin/api/health/ready"
        $newPid = (Get-NetTCPConnection -LocalPort 18775 -State Listen -ErrorAction Stop).OwningProcess
        if ($r.ok -eq $true -and $r.checks.database -eq $true -and $newPid -and $newPid -ne $oldPid) {
            $ready = $true
            break
        }
    } catch { }
    Start-Sleep -Seconds 2
}
if (-not $ready) { throw 'New web process has not passed readiness. Inspect without restarting it again.' }
Write-Output 'NEW_WEB_PROCESS_READY'
$admin = Get-Content -Raw -LiteralPath (Join-Path $web 'admin.private.json') | ConvertFrom-Json
$body = @{username=$admin.username;password=$admin.password} | ConvertTo-Json -Compress
$session = Invoke-RestMethod -Method Post -Uri "$origin/api/auth/login" -ContentType application/json -Body $body
if (-not $session.access_token) { throw 'Complete administrator login through the regular office UI.' }
$headers = @{Authorization=('Bearer ' + $session.access_token)}
$plugins = Invoke-RestMethod -TimeoutSec 10 -Uri "$origin/api/plugins" -Headers $headers
$active = @($plugins | Where-Object { $_.id -eq 'office-lamp' })
if ($active.Count -ne 1 -or $active[0].version -cne '0.8.12' -or $active[0].loaded -ne $true) {
    throw 'Plugin registry did not confirm exactly one loaded office-lamp 0.8.12.'
}
Write-Output 'REGISTRY_CONFIRMED_0.8.12'
