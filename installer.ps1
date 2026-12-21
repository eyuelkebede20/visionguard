<#
.SYNOPSIS
    Production & GPU Installer for VisionGuard AI (AI_Human_Recognition_System)
.DESCRIPTION
    Creates runtime directories, provisions a standalone Python 3.12 virtual environment,
    auto-detects NVIDIA GPU via nvidia-smi, installs CUDA PyTorch wheels first (probing
    cu128 -> cu126 -> cu124 with safe CPU fallback), deduplicates OpenCV to keep cv2.face,
    runs tools/gpu_check.py warmup -> runtime/compute.json, and freezes requirements-gpu.lock.
#>
param(
    [switch]$UseVenv,
    [switch]$RecreateVenv,
    [switch]$SkipPipInstall,
    [ValidateSet("Auto", "Cuda", "Cpu")]
    [string]$ComputeMode = "Auto",
    [string]$CudaIndex = "",
    [switch]$SkipWarmup,
    [string]$BootstrapAdminUser = "",
    [string]$BootstrapAdminPassword = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $ProjectRoot
$LogFile = Join-Path $ProjectRoot "installer.log"

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts][$Level] $Message"
    Write-Host $Message
    Add-Content -Path $LogFile -Value $line -ErrorAction SilentlyContinue
}

"=== VisionGuard AI Installer Started $(Get-Date -Format o) (ComputeMode=$ComputeMode) ===" | Set-Content -Path $LogFile
Write-Log "======================================================================"
Write-Log "VISIONGUARD AI - LOCAL GPU / CUDA & PRODUCTION INSTALLER"
Write-Log "======================================================================"

# 1. Locate standalone Python 3.11/3.12 (avoid Windows Store AppExecutionAlias and unsupported versions)
function Refresh-ProcessPath {
    $machinePath = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
    $combined = @($machinePath, $userPath) | Where-Object { $_ }
    if ($combined.Count -gt 0) {
        $env:PATH = ($combined -join ";")
    }
}

function Resolve-UvExe {
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($uvCmd) { return $uvCmd.Source }
    foreach ($p in @(
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links\uv.exe",
        "$env:USERPROFILE\.local\bin\uv.exe",
        "$env:LOCALAPPDATA\Programs\uv\uv.exe",
        "$env:CARGO_HOME\bin\uv.exe"
    )) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

function Test-CompatiblePython {
    param([string]$ExePath)
    if (-not $ExePath -or -not (Test-Path $ExePath)) { return $false }
    try {
        $ver = (& $ExePath -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null).Trim()
        return ($ver -eq "3.11" -or $ver -eq "3.12")
    } catch {
        return $false
    }
}

function Ensure-VcRedist {
    $sys32 = Join-Path $env:SystemRoot "System32"
    $hasVcRuntime = (Test-Path (Join-Path $sys32 "vcruntime140_1.dll")) -and (Test-Path (Join-Path $sys32 "msvcp140.dll"))
    if ($hasVcRuntime) { return }

    Write-Log "[SETUP] Microsoft Visual C++ 2015-2022 Redistributable (x64) appears missing." "WARN"
    $wingetCmd = Get-Command winget -ErrorAction SilentlyContinue
    if ($wingetCmd) {
        Write-Log "[SETUP] Attempting to install Microsoft.VCRedist.2015+.x64 via winget..."
        & $wingetCmd.Source install --id Microsoft.VCRedist.2015+.x64 -e --silent --accept-source-agreements --accept-package-agreements
        if ($LASTEXITCODE -eq 0) {
            Write-Log "[OK] Visual C++ Redistributable installed."
            return
        }
    }
    Write-Log "[WARN] If PyTorch/OpenCV DLL loading fails, install Visual C++ Redistributable x64 (https://aka.ms/vs/17/release/vc_redist.x64.exe)." "WARN"
}

function Find-PythonCandidates {
    $list = @()
    if ($env:APPDATA) {
        $uvPyDir = Join-Path $env:APPDATA "uv\python"
        if (Test-Path $uvPyDir) {
            $uvExes = Get-ChildItem -Path $uvPyDir -Filter "python.exe" -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match "cpython-3\.1[12]" } |
                Sort-Object FullName -Descending
            foreach ($exe in $uvExes) { $list += $exe.FullName }
        }
    }
    foreach ($p in @(
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "C:\Python312\python.exe",
        "C:\Python311\python.exe",
        "C:\Program Files\Python312\python.exe",
        "C:\Program Files\Python311\python.exe"
    )) {
        if ($p -and (Test-Path $p)) { $list += $p }
    }
    $pyOnPath = Get-Command python -ErrorAction SilentlyContinue
    if ($pyOnPath -and $pyOnPath.Source -notlike "*\WindowsApps\*" -and (Test-CompatiblePython $pyOnPath.Source)) {
        $list += $pyOnPath.Source
    }
    return $list
}

function Resolve-BasePython {
    $uvExe = Resolve-UvExe
    $candidates = @(Find-PythonCandidates)

    if ($candidates.Count -eq 0 -and -not $uvExe) {
        $wingetCmd = Get-Command winget -ErrorAction SilentlyContinue
        if ($wingetCmd) {
            Write-Log "[SETUP] Python 3.11/3.12 not found; attempting to install uv via winget..." "WARN"
            & $wingetCmd.Source install --id astral-sh.uv -e --silent --accept-source-agreements --accept-package-agreements
            Refresh-ProcessPath
            $uvExe = Resolve-UvExe
            if (-not $uvExe) {
                Write-Log "[SETUP] Trying Python 3.12 installation via winget..." "WARN"
                & $wingetCmd.Source install --id Python.Python.3.12 -e --silent --accept-source-agreements --accept-package-agreements
                Refresh-ProcessPath
                $candidates = @(Find-PythonCandidates)
            }
        }
    }

    if ($candidates.Count -eq 0 -and $uvExe) {
        Write-Log "[SETUP] Installing standalone Python 3.12 via uv..." "WARN"
        & $uvExe python install 3.12
        if ($LASTEXITCODE -eq 0) {
            $candidates = @(Find-PythonCandidates)
        }
    }

    if ($candidates.Count -gt 0) {
        return $candidates[0]
    }
    $pyOnPath = Get-Command python -ErrorAction SilentlyContinue
    if ($pyOnPath -and $pyOnPath.Source -notlike "*\WindowsApps\*") {
        Write-Log "[WARN] Falling back to PATH Python ($($pyOnPath.Source)); Python 3.12 is strongly recommended." "WARN"
        return $pyOnPath.Source
    }
    return $null
}

Ensure-VcRedist
$BasePython = Resolve-BasePython
if (-not $BasePython) {
    Write-Log "Python 3.11/3.12 is required and could not be auto-installed. Install Python 3.12 (64-bit) from python.org or 'winget install astral-sh.uv' and re-run." "ERROR"
    exit 1
}
Write-Log "[OK] Base Python: $BasePython"
& $BasePython --version

# 2. Create required directories
$Dirs = @(
    "$ProjectRoot\config\temp",
    "$ProjectRoot\config\torchinductor",
    "$ProjectRoot\database\backups",
    "$ProjectRoot\face_database",
    "$ProjectRoot\models",
    "$ProjectRoot\models\onnx",
    "$ProjectRoot\reports\pending_snapshots",
    "$ProjectRoot\logs",
    "$ProjectRoot\runtime"
)
foreach ($d in $Dirs) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Force -Path $d | Out-Null
    }
}
Write-Log "[OK] Runtime directories verified."

# 3. Virtual Environment Setup
$PythonExe = $BasePython
if ($UseVenv) {
    $VenvDir = Join-Path $ProjectRoot ".venv"
    if ($RecreateVenv -and (Test-Path $VenvDir)) {
        Write-Log "[SETUP] Removing existing .venv for clean rebuild..."
        try {
            Remove-Item -Recurse -Force $VenvDir -ErrorAction Stop
        } catch {
            Write-Log "[WARN] Direct removal of .venv hit locked files; moving aside..." "WARN"
            $staleVenv = "$VenvDir.old.$(Get-Date -Format 'yyyyMMddHHmmss')"
            Rename-Item -Path $VenvDir -NewName (Split-Path -Leaf $staleVenv) -ErrorAction Stop
        }
        if (Test-Path $VenvDir) {
            $staleVenv = "$VenvDir.old.$(Get-Date -Format 'yyyyMMddHHmmss')"
            Rename-Item -Path $VenvDir -NewName (Split-Path -Leaf $staleVenv) -ErrorAction Stop
        }
    }
    if (-not (Test-Path $VenvDir)) {
        Write-Log "[SETUP] Creating virtual environment at $VenvDir using $BasePython..."
        $uvExe = Resolve-UvExe
        if ($uvExe) {
            & $uvExe venv --seed --link-mode=copy --python $BasePython $VenvDir
        } else {
            & $BasePython -m venv $VenvDir
        }
    }
    $PythonExe = Join-Path $VenvDir "Scripts\python.exe"
    Write-Log "[OK] Using virtual environment: $PythonExe"
}

# 4. Probe NVIDIA GPU
$GpuDetected = $false
$NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($NvidiaSmi) {
    try {
        $gpuOut = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $gpuOut) {
            $GpuDetected = $true
            Write-Log "[GPU] Detected: $gpuOut"
        }
    } catch {
        $GpuDetected = $false
    }
}
if (-not $GpuDetected) {
    Write-Log "[GPU] No NVIDIA GPU detected via nvidia-smi." "WARN"
}

$TargetCuda = ($ComputeMode -eq "Cuda") -or ($ComputeMode -eq "Auto" -and $GpuDetected)
$CudaInstalled = $false

# 5. Install dependencies (PyTorch CUDA first, then base + gpu telemetry, then OpenCV dedup)
if (-not $SkipPipInstall) {
    $driveRoot = [System.IO.Path]::GetPathRoot($ProjectRoot)
    try {
        $driveInfo = New-Object System.IO.DriveInfo($driveRoot)
        $freeGb = [math]::Round($driveInfo.AvailableFreeSpace / 1GB, 2)
        Write-Log "[DISK] Available space on ${driveRoot}: $freeGb GB"
        if ($TargetCuda -and $freeGb -lt 8) {
            Write-Log "[WARN] Less than 8 GB free disk space; CUDA PyTorch wheels require ~2.5-3.0 GB download + unpack space." "WARN"
        }
    } catch { }

    & $PythonExe -m pip install --upgrade pip

    if ($TargetCuda) {
        $prevErrPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $PythonExe -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
        $alreadyCuda = ($LASTEXITCODE -eq 0)
        $ErrorActionPreference = $prevErrPref

        if ($alreadyCuda) {
            Write-Log "[OK] CUDA PyTorch is already installed and verified in environment."
            $CudaInstalled = $true
        } else {
            Write-Log "[SETUP] Installing CUDA-enabled PyTorch (~2.5-3.0 GB download)..."
            $Indexes = if ($CudaIndex) { @($CudaIndex) } else { @("cu128", "cu126", "cu124") }
            foreach ($idx in $Indexes) {
                Write-Log "[SETUP] Trying PyTorch CUDA index: https://download.pytorch.org/whl/$idx"
                try {
                    & $PythonExe -m pip install --upgrade --force-reinstall torch torchvision --index-url "https://download.pytorch.org/whl/$idx"
                    if ($LASTEXITCODE -eq 0) {
                        & $PythonExe -c "import torch, sys; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)"
                        if ($LASTEXITCODE -eq 0) {
                            $CudaInstalled = $true
                            Write-Log "[OK] CUDA PyTorch verified with index '$idx'."
                            break
                        }
                    }
                } catch {
                    Write-Log "[WARN] Index '$idx' failed: $_" "WARN"
                }
            }
            if (-not $CudaInstalled) {
                if ($ComputeMode -eq "Cuda") {
                    Write-Log "[ERROR] ComputeMode=Cuda requested, but no tested CUDA wheel index passed torch.cuda.is_available()." "ERROR"
                    exit 1
                }
                Write-Log "[WARN] CUDA wheel probe did not succeed; falling back to CPU PyTorch." "WARN"
                & $PythonExe -m pip install --upgrade torch torchvision
            }
        }
    } else {
        Write-Log "[SETUP] Installing CPU PyTorch..."
        & $PythonExe -m pip install --upgrade torch torchvision
    }

    $BaseReq = Join-Path $ProjectRoot "requirements-base.txt"
    $ReqFile = if (Test-Path $BaseReq) { $BaseReq } else { Join-Path $ProjectRoot "requirements.txt" }
    Write-Log "[SETUP] Installing base packages from $ReqFile..."
    & $PythonExe -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) {
        Write-Log "Base dependency installation failed." "ERROR"
        exit 1
    }

    if ($CudaInstalled) {
        $GpuReq = Join-Path $ProjectRoot "requirements-gpu.txt"
        if (Test-Path $GpuReq) {
            Write-Log "[SETUP] Installing optional GPU telemetry packages from requirements-gpu.txt..."
            & $PythonExe -m pip install -r $GpuReq
        }
        $OnnxGpuReq = Join-Path $ProjectRoot "requirements-onnx-gpu.txt"
        if (Test-Path $OnnxGpuReq) {
            Write-Log "[SETUP] Installing ONNX Runtime GPU from requirements-onnx-gpu.txt..."
            $prevErrPref = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            & $PythonExe -m pip install -r $OnnxGpuReq
            if ($LASTEXITCODE -ne 0) {
                Write-Log "[WARN] onnxruntime-gpu install failed; Stage B will use OpenCV CPU SFace." "WARN"
            }
            $ErrorActionPreference = $prevErrPref
        }
    }

    # Deduplicate OpenCV safely (wheels share cv2/ directory)
    Write-Log "[SETUP] Ensuring clean opencv-contrib-python installation (cv2.face)..."
    $prevErrPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $PythonExe -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python 2>$null | Out-Null
    $ErrorActionPreference = $prevErrPref
    & $PythonExe -m pip install --force-reinstall --no-deps "opencv-contrib-python>=4.10.0"
    & $PythonExe -c "import cv2; assert hasattr(cv2, 'face'), 'cv2.face missing after OpenCV reinstall'; assert hasattr(cv2, 'FaceDetectorYN'), 'FaceDetectorYN missing'; assert hasattr(cv2, 'FaceRecognizerSF'), 'FaceRecognizerSF missing'"
    if ($LASTEXITCODE -ne 0) {
        Write-Log "OpenCV contrib verification failed." "ERROR"
        exit 1
    }

    Write-Log "[FREEZE] Writing requirements-gpu.lock..."
    $LockOut = Join-Path $ProjectRoot "requirements-gpu.lock"
    & $PythonExe -m pip freeze | Set-Content -Path $LockOut -Encoding UTF8
    Write-Log "[OK] Dependencies installed and locked to requirements-gpu.lock."
}

# 5b. Download Stage B YuNet + SFace ONNX models if missing
$YunetPath = Join-Path $ProjectRoot "models\onnx\face_detection_yunet_2023mar.onnx"
$SfacePath = Join-Path $ProjectRoot "models\onnx\face_recognition_sface_2021dec.onnx"
if (-not (Test-Path $YunetPath) -or -not (Test-Path $SfacePath)) {
    Write-Log "[MODELS] Downloading YuNet + SFace ONNX face models (tools/download_face_models.py)..."
    $prevErrPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $PythonExe (Join-Path $ProjectRoot "tools\download_face_models.py")
    if ($LASTEXITCODE -ne 0) {
        Write-Log "[WARN] Could not download ONNX face models; Stage A LBPH fallback remains available." "WARN"
    }
    $ErrorActionPreference = $prevErrPref
} else {
    Write-Log "[OK] YuNet + SFace ONNX face models present."
}

# 6. Optional Non-Interactive Admin Bootstrap
if ($BootstrapAdminUser -and $BootstrapAdminPassword) {
    $env:BOOTSTRAP_ADMIN_USERNAME = $BootstrapAdminUser
    $env:BOOTSTRAP_ADMIN_PASSWORD = $BootstrapAdminPassword
    $env:BOOTSTRAP_FORCE_CHANGE = "1"
}

# 7. Pre-flight GPU/YOLO Warmup & App Schema Validation
$env:TEMP = "$ProjectRoot\config\temp"
$env:TMP = "$ProjectRoot\config\temp"
$env:TORCHINDUCTOR_CACHE_DIR = "$ProjectRoot\config\torchinductor"
$env:YOLO_CONFIG_DIR = "$ProjectRoot\config"
if (-not $env:OCCUPANCY_DB_PATH) {
    $env:OCCUPANCY_DB_PATH = "$ProjectRoot\database\system.db"
}

Write-Log "[VERIFY] Running GPU & YOLOv8 pre-flight check (tools/gpu_check.py)..."
$GpuCheckArgs = @((Join-Path $ProjectRoot "tools\gpu_check.py"))
if ($SkipWarmup) { $GpuCheckArgs += "--skip-warmup" }
if ($ComputeMode -eq "Cuda") { $GpuCheckArgs += "--require-cuda" }
if ($ComputeMode -eq "Cpu") { $GpuCheckArgs += @("--device", "cpu") }
& $PythonExe @GpuCheckArgs
if ($LASTEXITCODE -ne 0) {
    Write-Log "GPU pre-flight check failed." "ERROR"
    exit 1
}

Write-Log "[VERIFY] Validating Flask app, SQLite schema, and backup scheduler..."
& $PythonExe -B -c "
import app
assert app.db is not None
app.backup_scheduler.stop()
print('[OK] Flask app, SQLite schema, and backup scheduler verified.')
"
if ($LASTEXITCODE -ne 0) {
    Write-Log "Application verification failed." "ERROR"
    exit 1
}

Write-Log "======================================================================"
Write-Log "INSTALLATION COMPLETE"
Write-Log "Compute mode : $(if ($CudaInstalled) { 'CUDA GPU' } elseif ($ComputeMode -eq 'Cpu') { 'CPU' } else { 'CPU (fallback)' })"
Write-Log "Next step    : Copy .env.local.example to .env and run .\run_local.ps1"
Write-Log "======================================================================"
