@echo off
cd /d "%~dp0"
if not exist crm\node_modules call npm --prefix crm ci
if errorlevel 1 exit /b 1
call npm --prefix crm run build
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" crm_server.py
