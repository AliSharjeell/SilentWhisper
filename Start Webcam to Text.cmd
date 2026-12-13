@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Lib\site-packages\comtypes\__init__.py" (
    uv sync --frozen --python 3.12 --no-dev
    if errorlevel 1 (
        echo Setup needs uv and Python 3.12. See README.md.
        pause
        exit /b 1
    )
)
set "app=src-tauri\target\release\webcam-to-text.exe"
if not exist "%app%" (
    echo Building the Windows app for the first time...
    call npm.cmd ci --no-audit --no-fund
    if errorlevel 1 goto failed
    call npm.cmd run release
    if errorlevel 1 goto failed
)
start "" "%app%"
exit /b 0

:failed
echo Install Node.js, Rust MSVC and the Visual Studio C++ build tools. See README.md.
pause
exit /b 1
