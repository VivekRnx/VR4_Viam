@echo off
rem Double-click to start the live robot dashboard using this project's environment.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\dashboard.ps1" %*
if errorlevel 1 pause
