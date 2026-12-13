<#
.SYNOPSIS
    Database Backup, Verification & Restore Utility for AI_Human_Recognition_System
.EXAMPLE
    .\backup_restore.ps1 -Action Backup
    .\backup_restore.ps1 -Action List
    .\backup_restore.ps1 -Action Verify -BackupFile .\database\backups\system_backup_manual_20261206.zip
    .\backup_restore.ps1 -Action Restore -BackupFile .\database\backups\system_backup_manual_20261206.zip
    .\backup_restore.ps1 -Action Drill
#>
param(
    [ValidateSet("Backup", "Restore", "List", "Verify", "Drill")]
    [string]$Action = "Backup",
    [string]$BackupFile = "",
    [string]$Tag = "cli"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { "python" }
$env:OCCUPANCY_DB_PATH = "$ProjectRoot\database\system.db"

switch ($Action) {
    "Backup" {
        & $PythonExe -c "
from database.backup_manager import BackupManager
mgr = BackupManager()
res = mgr.backup_database(tag='$Tag')
print(res)
assert res.get('status') == 'SUCCESS', res
"
    }
    "List" {
        & $PythonExe -c "
import os
from datetime import datetime
from database.backup_manager import BackupManager
mgr = BackupManager()
files = mgr.list_backups()
if not files:
    print('No backups found in', mgr.backup_dir)
for p in files:
    sz = round(os.path.getsize(p)/1024, 1)
    dt = datetime.fromtimestamp(os.path.getmtime(p)).strftime('%Y-%m-%d %H:%M:%S')
    print(f'{dt}  {sz:8.1f} KB  {p}')
"
    }
    "Verify" {
        if (-not $BackupFile) {
            Write-Error "Provide -BackupFile for Verify action."
            exit 1
        }
        $Resolved = (Resolve-Path $BackupFile).Path
        & $PythonExe -c "
from database.backup_manager import BackupManager
mgr = BackupManager()
ok, detail = mgr.verify_backup(r'$Resolved')
print('Verified:', ok, '| Detail:', detail)
assert ok, detail
"
    }
    "Restore" {
        if (-not $BackupFile) {
            Write-Error "Provide -BackupFile for Restore action."
            exit 1
        }
        $Resolved = (Resolve-Path $BackupFile).Path
        & $PythonExe -c "
from database.backup_manager import BackupManager
mgr = BackupManager()
res = mgr.restore_database(r'$Resolved')
print(res)
assert res.get('status') == 'SUCCESS', res
"
    }
    "Drill" {
        $Resolved = ""
        if ($BackupFile) {
            $Resolved = (Resolve-Path $BackupFile).Path
        }
        & $PythonExe -c "
import json
from database.backup_manager import BackupManager
mgr = BackupManager()
target = r'$Resolved' or None
res = mgr.verify_restore_drill(target)
print(json.dumps(res, indent=2, default=str))
assert res.get('status') == 'SUCCESS', res
"
    }
}

exit $LASTEXITCODE
