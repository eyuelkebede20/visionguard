<#
.SYNOPSIS
    Deploy VisionGuard AI in GPU Docker mode on Windows (Docker Desktop + WSL2 NVIDIA GPU).
#>
param(
    [switch]$Build,
    [switch]$Postgres,
    [switch]$VerifyGpu,
    [switch]$Logs,
    [switch]$Stop
)

$ErrorActionPreference = "Stop"
$ProjectRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $ProjectRoot

$ComposeFile = "docker-compose.gpu.yml"
$EnvFile = ".env.gpu"
$EnvTemplate = ".env.gpu.example"

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker is not installed or not in PATH."
}

$ComposeArgs = @("-f", $ComposeFile)
if ($Postgres) { $ComposeArgs += @("--profile", "postgres") }

if ($Stop) {
    & docker compose @ComposeArgs down
    exit $LASTEXITCODE
}

if ($Logs) {
    & docker compose @ComposeArgs logs -f --tail=100
    exit $LASTEXITCODE
}

if ($VerifyGpu) {
    Write-Host "[CHECK] Verifying CUDA, YOLOv8, ONNX Runtime GPU, and OpenCV inside visionguard-gpu..."
    & docker compose @ComposeArgs exec visionguard-gpu python tools/gpu_check.py --require-cuda
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & docker compose @ComposeArgs exec visionguard-gpu python -c "import onnxruntime as ort; print('[ORT] Providers:', ort.get_available_providers())"
    exit $LASTEXITCODE
}

if (-not (Test-Path $EnvFile)) {
    Copy-Item $EnvTemplate $EnvFile
    $bytes = New-Object byte[] 32
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $secretHex = ($bytes | ForEach-Object { $_.ToString("x2") }) -join ""
    $content = Get-Content $EnvFile -Raw
    $content = $content.Replace("replace-with-64-hex-characters-generated-via-python-secrets", $secretHex)
    $utf8NoBom = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllText((Join-Path $ProjectRoot $EnvFile), $content, $utf8NoBom)
    Write-Host "[ENV] Created $EnvFile with a randomly generated FLASK_SECRET_KEY."
}

foreach ($dir in @(
    "config\temp",
    "config\torchinductor",
    "database\backups",
    "face_database",
    "captured_photos",
    "models\onnx",
    "reports\pending_snapshots",
    "runtime",
    "logs",
    "videos\uploads"
)) {
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
}

$UpArgs = @("up", "-d")
$hasImg = $false
$prevErrPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& docker image inspect visionguard-ai:gpu *> $null
if ($LASTEXITCODE -eq 0) { $hasImg = $true }
$ErrorActionPreference = $prevErrPref

if ($Build -or -not $hasImg) {
    $UpArgs += "--build"
}

Write-Host "[DEPLOY] Starting VisionGuard AI GPU container..."
& docker compose @ComposeArgs @UpArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$hostPort = "5000"
Get-Content $EnvFile | ForEach-Object {
    if ($_ -match '^HOST_PORT=(.+)$') { $hostPort = $Matches[1].Trim() }
}

Write-Host "[WAIT] Waiting for http://127.0.0.1:${hostPort}/health ..."
for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:${hostPort}/health" -TimeoutSec 3
        if ($resp.StatusCode -eq 200) {
            Write-Host "[READY] VisionGuard AI is live at http://127.0.0.1:${hostPort}"
            Write-Host "        Run '.\deploy_gpu.ps1 -VerifyGpu' to verify CUDA warmup inside the container."
            exit 0
        }
    } catch {}
    Start-Sleep -Seconds 2
}

Write-Warning "Server did not respond to /health within 60s. Run '.\deploy_gpu.ps1 -Logs' to inspect."
exit 1
