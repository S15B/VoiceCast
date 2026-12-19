@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"

where.exe uv >nul 2>&1
if errorlevel 1 (
    echo Install uv, then reopen start.cmd. See README.md.
    pause
    exit /b 1
)

uv run --locked --no-dev -m app.launch
if errorlevel 1 (
    pause
    exit /b 1
)
