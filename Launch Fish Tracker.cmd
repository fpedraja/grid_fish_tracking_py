@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "TRACKER_PYTHON=.venv\python.exe"
if not exist "%TRACKER_PYTHON%" set "TRACKER_PYTHON=.venv\Scripts\python.exe"
if not exist "%TRACKER_PYTHON%" (
    echo The project Python environment was not found. See README.md for setup.
    pause
    exit /b 1
)
"%TRACKER_PYTHON%" main.py
if errorlevel 1 pause
