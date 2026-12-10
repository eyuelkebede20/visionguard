<#
.SYNOPSIS
    Single-PC Unified Local Launcher for VisionGuard AI
.DESCRIPTION
    Runs the complete application (all configured cameras + GPU/CPU inference +
    Waitress web console + SQLite WAL) inside one local process.
    Optionally registers or removes a Windows Scheduled Task for auto-start at logon.
#>
param(
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 5000,
    [int]$Threads = 24,
    [switch]$OpenBrowser,
    [switch]$InstallScheduledTask,
    [switch]$UninstallScheduledTask
)

$ErrorActionPreference = "Stop"
$ProjectRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $ProjectRoot

$TaskName = "VisionGuardAI_LocalServer"
if ($UninstallScheduledTask) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "[TASK] Removed scheduled task '$TaskName'."
    exit 0
}
if ($InstallScheduledTask) {
    $psExe = (Get-Command powershell.exe).Source
    $scriptPath = Join-Path $ProjectRoot "run_local.ps1"
    $action = New-ScheduledTaskAction -Execute $psExe -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$scriptPath`" -BindHost $BindHost -Port $Port -Threads $Threads" -WorkingDirectory $ProjectRoot
    $trigger = New-ScheduledTaskTrigger -AtLogOn
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Description "VisionGuard AI Local Multi-Camera Server" -Force | Out-Null
    Write-Host "[TASK] Registered scheduled task '$TaskName' (runs at logon)."
    exit 0
}

foreach ($dir in @(
    "$ProjectRoot\config\temp",
    "$ProjectRoot\config\torchinductor",
    "$ProjectRoot\database\backups",
    "$ProjectRoot\reports\pending_snapshots",
    "$ProjectRoot\face_database",
    "$ProjectRoot\runtime",
    "$ProjectRoot\logs"
)) {
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
}

$EnvFile = Join-Path $ProjectRoot ".env"
$LocalExample = Join-Path $ProjectRoot ".env.local.example"
if (-not (Test-Path $EnvFile) -and (Test-Path $LocalExample)) {
    Copy-Item $LocalExample $EnvFile
    Write-Host "[ENV] Created .env from .env.local.example for local HTTP mode."
}

$env:TEMP = "$ProjectRoot\config\temp"
$env:TMP = "$ProjectRoot\config\temp"
$env:TORCHINDUCTOR_CACHE_DIR = "$ProjectRoot\config\torchinductor"
$env:YOLO_CONFIG_DIR = "$ProjectRoot\config"
$env:OCCUPANCY_DB_PATH = "$ProjectRoot\database\system.db"
$env:CLOUD_DASHBOARD_ONLY = "0"
$env:MULTI_CAMERA_ENABLED = "1"
$env:FLASK_HOST = $BindHost
$env:PORT = "$Port"
$env:FLASK_PORT = "$Port"
$env:WAITRESS_THREADS = "$Threads"

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

Write-Host "======================================================================"
Write-Host "VISIONGUARD AI - UNIFIED LOCAL GPU / MULTI-CAMERA SERVER"
Write-Host "======================================================================"
Write-Host "Python      : $PythonExe"
Write-Host "Local URL   : http://127.0.0.1:$Port"
Write-Host "Threads     : $Threads (Waitress WSGI)"
Write-Host "Cameras     : Managed automatically at boot from config/settings.yaml"
Write-Host "======================================================================"

if ($OpenBrowser) {
    Start-Job -ScriptBlock {
        param($u)
        Start-Sleep -Seconds 3
        Start-Process $u
    } -ArgumentList "http://127.0.0.1:$Port" | Out-Null
}

& $PythonExe .\wsgi.py
exit $LASTEXITCODE
