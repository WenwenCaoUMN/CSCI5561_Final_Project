@echo off
cd /d "%~dp0"
if "%~1"=="" (
    echo Drag qwen25omni3b_text_refresh.zip onto this file to validate and import it.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" import_text_refresh.py "%~1"
if errorlevel 1 (
    echo Import failed. Read the error above before retrying.
)
pause
