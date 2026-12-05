@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Set up the project's Python environment first. See README.md.
    exit /b 1
)
".venv\Scripts\python.exe" -B -m web_visualization.server --release %*
exit /b %errorlevel%
