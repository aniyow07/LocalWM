@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m lastlocal.play --model runs/wm3 --ae runs/ae_c %*
if errorlevel 1 pause
