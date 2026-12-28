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
$PlaceholderSecret = "replace-with-64-hex-characters-generated-via-python-secrets"
if (-not (Test-Path $EnvFile) -and (Test-Path $LocalExample)) {
    Copy-Item $LocalExample $EnvFile
    Write-Host "[ENV] Created .env from .env.local.example for local HTTP mode."
}
if (Test-Path $EnvFile) {
    $envContent = Get-Content $EnvFile -Raw
    if ($envContent -and $envContent.Contains($PlaceholderSecret)) {
        $bytes = New-Object byte[] 32
        [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
        $secretHex = ($bytes | ForEach-Object { $_.ToString("x2") }) -join ""
        $envContent = $envContent.Replace($PlaceholderSecret, $secretHex)
        $utf8NoBom = New-Object System.Text.UTF8Encoding $false
        [System.IO.File]::WriteAllText($EnvFile, $envContent, $utf8NoBom)
        Write-Host "[ENV] Generated unique FLASK_SECRET_KEY in .env."
    }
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

$PortBusy = $false
try {
    $probe = New-Object System.Net.Sockets.TcpClient
    $iar = $probe.BeginConnect("127.0.0.1", $Port, $null, $null)
    if ($iar.AsyncWaitHandle.WaitOne(300, $false)) {
        $probe.EndConnect($iar)
        $PortBusy = $true
    }
    $probe.Close()
} catch { }
if ($PortBusy) {
    Write-Host "[ERROR] Port $Port is already in use by another process." -ForegroundColor Red
    Write-Host "[HINT] Stop the existing server on port $Port or run: start_visionguard.bat --port 5001" -ForegroundColor Yellow
    exit 1
}

$PrimaryIp = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object {
        $_.IPAddress -ne "127.0.0.1" -and
        $_.IPAddress -notlike "169.254.*" -and
        $_.AddressState -eq "Preferred"
    } |
    Sort-Object InterfaceMetric |
    Select-Object -First 1).IPAddress

Write-Host "======================================================================"
Write-Host "VISIONGUARD AI - UNIFIED LOCAL GPU / MULTI-CAMERA SERVER"
Write-Host "======================================================================"
Write-Host "Python      : $PythonExe"
Write-Host "Local URL   : http://127.0.0.1:$Port"
if ($PrimaryIp) {
    Write-Host "LAN URL     : http://${PrimaryIp}:$Port"
}
Write-Host "Threads     : $Threads (Waitress WSGI)"
Write-Host "Cameras     : Managed automatically at boot from config/settings.yaml"
Write-Host "======================================================================"

if ($OpenBrowser) {
    Start-Job -ScriptBlock {
        param($u, $healthUrl)
        for ($i = 0; $i -lt 120; $i++) {
            try {
                $resp = Invoke-WebRequest -UseBasicParsing -Uri $healthUrl -TimeoutSec 2
                if ($resp.StatusCode -eq 200) {
                    Start-Process $u
                    return
                }
            } catch { }
            Start-Sleep -Seconds 1
        }
    } -ArgumentList "http://127.0.0.1:$Port", "http://127.0.0.1:$Port/health" | Out-Null
}

& $PythonExe .\wsgi.py
exit $LASTEXITCODE
