@echo off
REM Start the Agent Market Place.
setlocal EnableDelayedExpansion
title Agent Market Place Launcher

echo.
echo ==============================================================
echo                 AGENT MARKET PLACE LAUNCHER
echo ==============================================================
echo.

REM 1. Check Python
echo [1/3] Checking Python installation...
python --version >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in your PATH.
    echo Please install Python 3.10 or 3.11 from python.org
    pause
    exit /b 1
)
echo [OK] Python found.
echo.

REM 2. Check Ollama
echo [2/3] Checking Ollama backend...
curl -s http://127.0.0.1:11434 >nul
if %errorlevel% neq 0 (
    echo [ERROR] Ollama is not running!
    echo.
    echo To fix this:
    echo 1. Install Ollama from https://ollama.com
    echo 2. Open a new terminal and type: ollama serve
    echo 3. Run this script again.
    echo.
    pause
    exit /b 1
)
echo [OK] Ollama is running.
echo.

REM 3. Check Dependencies
echo [3/3] Checking Python dependencies...
python -c "import streamlit, fastapi, uvicorn, requests, ollama, pydantic, openai" >nul 2>nul
if %errorlevel% neq 0 (
    echo [WARN] Required Python packages are missing.
    echo Installing them now...
    python -m pip install -r requirements.txt
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)
echo [OK] All dependencies are ready.
echo.

echo ==============================================================
echo Starting the Application Services...
echo ==============================================================
echo.

echo - Starting FastAPI Backend (Port 8000)...
REM Kill any existing process on port 8000 to prevent Address in Use errors
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 " ^| findstr "LISTENING" 2^>nul') do (
    taskkill /F /PID %%a >nul 2>nul
)
start "Agent Market Place Backend" cmd /k "python -m uvicorn server:app --host 127.0.0.1 --port 8000"

echo - Waiting for backend to initialize (3 seconds)...
timeout /t 3 >nul

echo - Starting Streamlit Frontend...
start http://127.0.0.1:8501
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.fileWatcherType none
