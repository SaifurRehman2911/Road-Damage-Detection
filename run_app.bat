@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM RoadWatch PK - Single-Command Windows 11 Launcher (No Docker / No WSL)
REM Starts FastAPI + Uvicorn (serving pre-built static React frontend) in ONE process.
REM ============================================================================

for %%I in ("%~dp0.") do set "PROJ_ROOT=%%~fI"
cd /d "%PROJ_ROOT%"

echo ==============================================================
echo  RoadWatch PK - South Asian Road Hazard Reporting Web App
echo  Workspace: %PROJ_ROOT%
echo ==============================================================

REM 1. Ensure Python virtual environment exists
if not exist "%PROJ_ROOT%\.venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment in .venv ...
    python -m venv "%PROJ_ROOT%\.venv"
    if errorlevel 1 (
        echo [ERROR] Could not create .venv. Make sure Python 3.10+ is on PATH.
        pause
        exit /b 1
    )
)

set "VENV_PY=%PROJ_ROOT%\.venv\Scripts\python.exe"

REM 2. Install backend dependencies on first run only
if not exist "%PROJ_ROOT%\backend\.venv_ready" (
    echo [2/4] First run: installing Python dependencies from backend\requirements.txt ...
    "%VENV_PY%" -m pip install -r "%PROJ_ROOT%\backend\requirements.txt"
    if errorlevel 1 (
        echo [ERROR] pip install failed.
        pause
        exit /b 1
    )
    echo ready > "%PROJ_ROOT%\backend\.venv_ready"
) else (
    echo [2/4] Python dependencies already installed - backend\.venv_ready found.
)

REM 3. Build frontend once if frontend\dist\index.html is missing
if not exist "%PROJ_ROOT%\frontend\dist\index.html" (
    echo [3/4] Building React frontend once into frontend\dist ...
    where npm >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Node.js / npm is required to build frontend\dist once.
        pause
        exit /b 1
    )
    if not exist "%PROJ_ROOT%\frontend\node_modules" (
        call npm --prefix "%PROJ_ROOT%\frontend" install
        if errorlevel 1 (
            echo [ERROR] npm install failed.
            pause
            exit /b 1
        )
    )
    call npm --prefix "%PROJ_ROOT%\frontend" run build
    if errorlevel 1 (
        echo [ERROR] Frontend build failed.
        pause
        exit /b 1
    )
) else (
    echo [3/4] Pre-built frontend found at frontend\dist.
)

REM 4. Create default backend\.env from backend\.env.example if missing
if not exist "%PROJ_ROOT%\backend\.env" (
    if exist "%PROJ_ROOT%\backend\.env.example" (
        copy /Y "%PROJ_ROOT%\backend\.env.example" "%PROJ_ROOT%\backend\.env" >nul
        echo [INFO] Created backend\.env from backend\.env.example - edit ADMIN_PASSWORD before sharing.
    )
)

set "HOST=127.0.0.1"
set "PORT=8000"
if not "%ROADWATCH_PORT%"=="" set "PORT=%ROADWATCH_PORT%"

echo [4/4] Starting RoadWatch PK on http://%HOST%:%PORT% ...
echo       Press Ctrl+C in this window to stop the server.

REM Open browser automatically after server warmup unless disabled
if "%ROADWATCH_NO_BROWSER%"=="1" goto :start_server
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 40; $i++) { try { $r = Invoke-RestMethod -Uri 'http://%HOST%:%PORT%/api/health' -TimeoutSec 1; if ($r.status -eq 'ok') { Start-Process 'http://%HOST%:%PORT%'; break } } catch {}; Start-Sleep -Milliseconds 250 }"

:start_server
"%VENV_PY%" -m uvicorn backend.main:app --host %HOST% --port %PORT% --workers 1
endlocal
