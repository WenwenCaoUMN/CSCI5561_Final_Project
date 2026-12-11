@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The project Python environment is missing.
    echo Follow README.md to prepare the environment before starting search.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" search_window.py --open-browser
if errorlevel 1 pause
