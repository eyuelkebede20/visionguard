param(
    [switch]$ValidateOnly,
    [int]$AutoCloseSeconds = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $ProjectRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

Write-Host "================================================================================"
Write-Host "AI HUMAN RECOGNITION SYSTEM (AMSALU) - PRODUCTION LAUNCHER"
Write-Host "================================================================================"

# 1. Ensure local writable runtime & storage directories exist
$RequiredDirs = @(
    "$ProjectRoot\config\temp",
    "$ProjectRoot\config\torchinductor",
    "$ProjectRoot\database\backups",
    "$ProjectRoot\reports\pending_snapshots"
)

foreach ($dir in $RequiredDirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
}

# 2. Configure isolated environment variables
$env:TEMP = "$ProjectRoot\config\temp"
$env:TMP = "$ProjectRoot\config\temp"
$env:TORCHINDUCTOR_CACHE_DIR = "$ProjectRoot\config\torchinductor"
$env:YOLO_CONFIG_DIR = "$ProjectRoot\config"
$env:OCCUPANCY_DB_PATH = "$ProjectRoot\database\system.db"

if ($AutoCloseSeconds -gt 0) {
    $env:OCCUPANCY_AUTO_CLOSE = "$AutoCloseSeconds"
}

Write-Host "[ENV] TEMP / TMP              = $env:TEMP"
Write-Host "[ENV] TORCHINDUCTOR_CACHE_DIR = $env:TORCHINDUCTOR_CACHE_DIR"
Write-Host "[ENV] YOLO_CONFIG_DIR         = $env:YOLO_CONFIG_DIR"
Write-Host "[ENV] OCCUPANCY_DB_PATH       = $env:OCCUPANCY_DB_PATH"

# 3. Startup pre-flight validation & automatic database backup
$PreflightCode = @"
import os, sys, yaml
root = r'$ProjectRoot'
app_dir = root
sys.path.insert(0, app_dir)
import cv2
from ultralytics import YOLO
from database.db_manager import DatabaseManager, get_db_path, get_label_map_path, get_face_trainer_path, load_settings
from database.backup_manager import BackupManager

cfg = load_settings()
db = DatabaseManager()
bm = BackupManager(db_path=db.db_path)
b_res = bm.auto_backup_if_due()
assert os.path.exists(os.path.join(app_dir, 'yolov8n.pt')), 'Missing yolov8n.pt'
assert os.path.exists(get_face_trainer_path()), 'Missing face_trainer.yml'
assert os.path.exists(get_label_map_path()), 'Missing label_map.json'
print('[PREFLIGHT] Mode:', cfg.get('system', {}).get('deployment_mode'))
print('[PREFLIGHT] DB:', db.db_path)
print('[PREFLIGHT] Backup:', b_res.get('status'), b_res.get('backup_path'))
print('[PREFLIGHT] OpenCV:', cv2.__version__, '| Face:', hasattr(cv2, 'face'))
"@

& $PythonExe -c $PreflightCode
if ($LASTEXITCODE -ne 0) {
    Write-Error "Startup pre-flight validation failed."
    exit 1
}

if ($ValidateOnly) {
    Write-Host "[LAUNCHER] Validation-only mode completed successfully."
    exit 0
}

# 4. Launch main production application
Write-Host "[LAUNCHER] Starting main.py..."
& $PythonExe .\main.py
exit $LASTEXITCODE
