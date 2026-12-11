@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The project Python environment is missing. See README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" video_search_window.py --open-browser
if errorlevel 1 pause
