@echo off
rem Double-click to start ClearAir. The first run installs what it needs.
cd /d "%~dp0"
if exist .venv\ready goto start
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
if errorlevel 1 (
  echo Python 3.10 or newer is needed. Get it from https://www.python.org/downloads/
  pause
  exit /b 1
)
.venv\Scripts\python -m pip install -r requirements.txt
if errorlevel 1 (
  echo The install failed. Check your internet connection and run this again.
  pause
  exit /b 1
)
echo ok> .venv\ready
:start
.venv\Scripts\python -m clearair %*
if errorlevel 1 pause
