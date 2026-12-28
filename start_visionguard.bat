@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"
title VisionGuard AI - Launcher

set "FORCE_SETUP=0"
set "COMPUTE_MODE=Auto"
set "OPEN_BROWSER=1"
set "NO_PAUSE=0"
set "APP_PORT=5000"

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--setup" (
    set "FORCE_SETUP=1"
    shift
    goto parse_args
)
if /i "%~1"=="--reinstall" (
    set "FORCE_SETUP=1"
    shift
    goto parse_args
)
if /i "%~1"=="--cuda" (
    set "COMPUTE_MODE=Cuda"
    shift
    goto parse_args
)
if /i "%~1"=="--cpu" (
    set "COMPUTE_MODE=Cpu"
    shift
    goto parse_args
)
if /i "%~1"=="--no-browser" (
    set "OPEN_BROWSER=0"
    shift
    goto parse_args
)
if /i "%~1"=="--no-pause" (
    set "NO_PAUSE=1"
    shift
    goto parse_args
)
if /i "%~1"=="--port" (
    if "%~2"=="" (
        echo [ERROR] --port requires a port number.
        goto fail
    )
    set "APP_PORT=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--help" goto show_help
if /i "%~1"=="-h" goto show_help
echo [WARN] Ignoring unknown option: %~1
shift
goto parse_args

:show_help
echo.
echo VisionGuard AI - Windows One-Click Setup ^& Launcher
echo.
echo Usage: start_visionguard.bat [options]
echo   --setup / --reinstall   Rebuild .venv and reinstall dependencies
echo   --cuda                  Require NVIDIA CUDA PyTorch during setup
echo   --cpu                   Install CPU-only PyTorch during setup
echo   --port ^<N^>              Web server port (default: 5000)
echo   --no-browser            Do not open browser automatically
echo   --no-pause              Do not wait for keypress on error
echo.
exit /b 0

:args_done
for /f "delims=0123456789" %%A in ("%APP_PORT%") do (
    echo [ERROR] Invalid port number: %APP_PORT%
    goto fail
)
if %APP_PORT% LSS 1 (
    echo [ERROR] Port number must be between 1 and 65535.
    goto fail
)
if %APP_PORT% GTR 65535 (
    echo [ERROR] Port number must be between 1 and 65535.
    goto fail
)

echo ======================================================================
echo VISIONGUARD AI - WINDOWS ONE-CLICK SETUP ^& LAUNCHER
echo ======================================================================

where powershell >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Windows PowerShell is required but was not found in PATH.
    goto fail
)

if not exist "%~dp0config\temp" mkdir "%~dp0config\temp" >nul 2>&1
if not exist "%~dp0config\torchinductor" mkdir "%~dp0config\torchinductor" >nul 2>&1
set "TEMP=%~dp0config\temp"
set "TMP=%~dp0config\temp"
set "TORCHINDUCTOR_CACHE_DIR=%~dp0config\torchinductor"
set "YOLO_CONFIG_DIR=%~dp0config"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "NEED_SETUP=%FORCE_SETUP%"

if not exist "%VENV_PY%" (
    echo [SETUP] Virtual environment .venv not found. First-time setup will run.
    set "NEED_SETUP=1"
) else if "%FORCE_SETUP%"=="0" (
    "%VENV_PY%" -c "import flask, cv2, torch, ultralytics, waitress, yaml; assert hasattr(cv2, 'face')" >nul 2>&1
    if errorlevel 1 (
        echo [SETUP] Existing .venv is incomplete or missing packages. Running installer...
        set "NEED_SETUP=1"
    )
)

if "%NEED_SETUP%"=="1" (
    echo.
    echo [SETUP] Provisioning Python 3.12, GPU/CUDA or CPU PyTorch, OpenCV, and models...
    echo [SETUP] Details will be logged to installer.log
    echo.
    set "RECREATE_FLAG="
    if "%FORCE_SETUP%"=="1" (
        if exist "%~dp0.venv" set "RECREATE_FLAG=-RecreateVenv"
    )
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer.ps1" -UseVenv !RECREATE_FLAG! -ComputeMode %COMPUTE_MODE%
    if errorlevel 1 (
        echo.
        echo [ERROR] Installation failed. Check installer.log for details.
        goto fail
    )
) else (
    echo [OK] Verified virtual environment: .venv\Scripts\python.exe
    if not exist "%~dp0models\onnx\face_detection_yunet_2023mar.onnx" (
        echo [MODELS] Downloading Stage B YuNet + SFace ONNX models...
        "%VENV_PY%" "%~dp0tools\download_face_models.py"
    ) else if not exist "%~dp0models\onnx\face_recognition_sface_2021dec.onnx" (
        echo [MODELS] Downloading Stage B YuNet + SFace ONNX models...
        "%VENV_PY%" "%~dp0tools\download_face_models.py"
    )
    if not exist "%~dp0yolov8n.pt" (
        echo [WARMUP] Running initial YOLOv8n + compute check...
        "%VENV_PY%" "%~dp0tools\gpu_check.py"
    ) else if not exist "%~dp0runtime\compute.json" (
        echo [WARMUP] Generating runtime\compute.json...
        "%VENV_PY%" "%~dp0tools\gpu_check.py"
    )
)

echo.
echo [START] Launching VisionGuard AI on http://127.0.0.1:%APP_PORT% ...
echo [INFO] Press Ctrl+C in this window to stop the server.
echo.

set "BROWSER_FLAG="
if "%OPEN_BROWSER%"=="1" set "BROWSER_FLAG=-OpenBrowser"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_local.ps1" -BindHost 0.0.0.0 -Port %APP_PORT% !BROWSER_FLAG!
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] VisionGuard AI exited with code %EXIT_CODE%.
    goto fail
)
exit /b 0

:fail
if "%NO_PAUSE%"=="0" (
    echo.
    pause
)
exit /b 1
