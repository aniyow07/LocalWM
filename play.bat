@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m lastlocal.play %*
if errorlevel 1 pause
