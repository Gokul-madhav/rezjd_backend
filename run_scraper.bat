@echo off
setlocal
REM Runs the RezJd scraper engine on this PC. Needs only this folder and its environments.secrets.json.
REM Close the window or press Ctrl+C to stop it.
cd /d "%~dp0"
set "PY="
for %%V in (.venv-local .venv315 .venv) do (
    if not defined PY if exist "%%V\Scripts\python.exe" (
        "%%V\Scripts\python.exe" -c "import apscheduler, curl_cffi" >nul 2>&1 && set "PY=%%V\Scripts\python.exe"
    )
)
if not defined PY (
    echo [ERROR] No working virtualenv found. Create one:
    echo   python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt -c constraints.txt
    pause
    exit /b 1
)
"%PY%" -m app.scraper_engine
pause
