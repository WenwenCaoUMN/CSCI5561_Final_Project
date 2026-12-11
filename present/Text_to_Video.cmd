@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo The project Python environment is missing. See README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/status', timeout=3)" >nul 2>&1
if not errorlevel 1 (
    ".venv\Scripts\python.exe" -c "import webbrowser; webbrowser.open('http://127.0.0.1:7860')"
    exit /b 0
)
".venv\Scripts\python.exe" search_window.py --open-browser
if errorlevel 1 pause
