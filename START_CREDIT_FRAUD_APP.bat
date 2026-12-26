@echo off
title Credit Card Fraud Detection - Streamlit App
cd /d "%~dp0"

echo ========================================================
echo  Starting Credit Card Fraud Detection Application...
echo  Keep this window open while using the app.
echo ========================================================
echo.

if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\streamlit.exe
    echo Please create the environment and install requirements.txt first.
    pause
    exit /b 1
)

".venv\Scripts\streamlit.exe" run "app\streamlit_app.py"

echo.
echo Application stopped.
pause
