@echo off
rem One-time setup on Windows. Needs Python 3.11 (tick "Add to PATH" when installing).
cd /d "%~dp0"
py -3.11 --version >nul 2>&1 || (echo Python 3.11 was not found. Install it from python.org and run this again. & pause & exit /b 1)
if not exist .venv py -3.11 -m venv .venv || goto :fail
.venv\Scripts\python -m pip install -r requirements.txt || goto :fail
.venv\Scripts\python scripts\download_model.py || goto :fail
echo.
echo Setup finished. Double-click run.bat to start RigVerse.
pause
exit /b 0
:fail
echo.
echo Setup stopped because of the error above.
pause
exit /b 1
