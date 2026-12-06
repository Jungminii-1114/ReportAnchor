@echo off
setlocal
chcp 65001 >nul
title ReportAnchor

set "SCRIPT_DIR=%~dp0"
set "PS_SCRIPT=%SCRIPT_DIR%prototype\start-local.ps1"

if not exist "%PS_SCRIPT%" (
    echo [ERROR] Launcher script not found: "%PS_SCRIPT%"
    pause
    exit /b 1
)

where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
    pwsh -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%" -PauseOnError %*
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%" -PauseOnError %*
)

exit /b %ERRORLEVEL%