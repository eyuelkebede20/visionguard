param(
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 5000,
    [int]$Threads = 24
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$RequiredDirs = @(
    "$ProjectRoot\config\temp",
    "$ProjectRoot\config\torchinductor",
    "$ProjectRoot\database\backups",
    "$ProjectRoot\reports\pending_snapshots",
    "$ProjectRoot\face_database"
)
foreach ($dir in $RequiredDirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
}

$env:TEMP = "$ProjectRoot\config\temp"
$env:TMP = "$ProjectRoot\config\temp"
$env:TORCHINDUCTOR_CACHE_DIR = "$ProjectRoot\config\torchinductor"
$env:YOLO_CONFIG_DIR = "$ProjectRoot\config"
$env:OCCUPANCY_DB_PATH = "$ProjectRoot\database\system.db"
$env:FLASK_HOST = $BindHost
$env:FLASK_PORT = "$Port"
$env:WSGI_THREADS = "$Threads"

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

# Detect active IPv4 network interfaces & primary LAN IP
$Interfaces = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object {
        $_.IPAddress -ne "127.0.0.1" -and
        $_.IPAddress -notlike "169.254.*" -and
        $_.AddressState -eq "Preferred"
    } |
    Sort-Object InterfaceMetric

$PrimaryIp = ($Interfaces | Where-Object { $_.InterfaceAlias -like "*Wi-Fi*" } | Select-Object -First 1).IPAddress
if (-not $PrimaryIp) {
    $PrimaryIp = ($Interfaces | Select-Object -First 1).IPAddress
}

# Automatically configure Windows Firewall rule if running elevated
$RuleName = "AI Human Recognition System (TCP $Port)"
$ExistingRule = Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue
if (-not $ExistingRule) {
    $IsAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator
    )
    if ($IsAdmin) {
        New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port -Profile Any | Out-Null
        Write-Host "[FIREWALL] Added inbound rule '$RuleName' for TCP port $Port."
    } else {
        Write-Host "[FIREWALL] Inbound rule '$RuleName' not found. Run PowerShell as Administrator and execute .\network_diagnostics.ps1 -FixFirewall to allow LAN devices."
    }
} else {
    Write-Host "[FIREWALL] Inbound rule '$RuleName' is active."
}

Write-Host "======================================================================"
Write-Host "VISIONGUARD AI - MULTI-DEVICE LAN SERVER (Waitress WSGI)"
Write-Host "======================================================================"
Write-Host "Bind Address       : ${BindHost}:${Port} (Threads: $Threads)"
Write-Host "Local URL          : http://127.0.0.1:${Port}"
if ($Interfaces) {
    Write-Host "Network Interfaces :"
    foreach ($iface in $Interfaces) {
        Write-Host ("  - {0,-22} http://{1}:{2}" -f $iface.InterfaceAlias, $iface.IPAddress, $Port)
    }
    Write-Host "Recommended LAN URL: http://${PrimaryIp}:${Port}"
} else {
    Write-Host "Recommended LAN URL: No active non-loopback IPv4 interface detected"
}
Write-Host "======================================================================"

& $PythonExe .\wsgi.py
exit $LASTEXITCODE
