@echo off
cd /d "%~dp0"
if not exist .venv (echo Run setup.bat first. & pause & exit /b 1)
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8000"
.venv\Scripts\python -m uvicorn backend.main:app --port 8000
pause
