@echo off
rem One-time setup: Python virtual environment in .venv with the training packages.
rem Needs Python 3.12 (py launcher). Add "gpu" to also install torch-directml (Windows GPU training).
cd /d "%~dp0"
py -3.12 -m venv .venv || goto :err
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :err
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :err
if /i "%1"=="gpu" ".venv\Scripts\python.exe" -m pip install torch-directml==0.2.5.dev240914 || goto :err
echo.
echo Setup done. Put library folders under data\ and run train.bat
pause
exit /b 0
:err
echo.
echo Setup failed (see the messages above).
pause
exit /b 1
