@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    uv sync --frozen --python 3.12 --no-dev
    if errorlevel 1 (
        echo Setup needs uv and Python 3.12. See README.md.
        pause
        exit /b 1
    )
)
start "" ".venv\Scripts\pythonw.exe" -m lipreader app
