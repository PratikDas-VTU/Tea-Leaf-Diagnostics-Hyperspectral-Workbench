@echo off
title Tea Leaf Analyser

cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo  ERROR: Python not found in PATH.
    echo  Install Python 3.11+ and ensure it is added to PATH during setup.
    echo.
    pause
    exit /b 1
)

echo.
echo  Starting Tea Leaf Analyser...
echo  The browser will open automatically.
echo  To stop the server, close this window or press Ctrl+C.
echo.

python app.py --browser

if errorlevel 1 (
    echo.
    echo  The application exited with an error. Check the output above.
    pause
)
