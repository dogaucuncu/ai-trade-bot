@echo off
title AI Trade Bot

echo ==========================================
echo       Starting AI Trade Bot
echo ==========================================
echo.

:: Check if the virtual environment exists
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found in the 'venv' folder.
    echo Please ensure the project is set up correctly.
    pause
    exit /b 1
)

:: Run the bot
echo [INFO] Launching the bot engine...
echo [INFO] The dashboard opens in your default browser as soon as it is ready.
echo.
.\venv\Scripts\python.exe main.py --open

echo.
echo ==========================================
echo Bot has stopped or crashed.
pause
