@echo off
chcp 65001 >nul
powershell -ExecutionPolicy Bypass -File "%~dp0start_tts.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [Error] Server exited with code %ERRORLEVEL%.
    pause
)
