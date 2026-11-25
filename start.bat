@echo off
setlocal enabledelayedexpansion
title Chat Insights Launcher
cd /d "%~dp0"

echo [1/4] Checking Python environment...
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
)

python -c "import pandas, wordcloud, emoji, urlextract" 2>nul
if errorlevel 1 (
    echo Installing missing Python packages...
    pip install -r requirements.txt
)

echo [2/4] Checking Ollama installation...
where ollama >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Ollama is not installed. Charts will work, but AI Copilot will be unavailable.
    echo          Install from https://ollama.com and re-run this script.
    goto :launch
)

echo [3/4] Starting Ollama service and pulling model...
:: Check if Ollama is already responding
curl -s -o nul -w "" http://127.0.0.1:11434/ >nul 2>&1
if errorlevel 1 (
    echo Starting Ollama in background...
    start "" /B ollama serve >nul 2>&1

    :: Wait up to 15 seconds for Ollama to become ready
    set READY=0
    for /L %%i in (1,1,15) do (
        if !READY! == 0 (
            timeout /t 1 /nobreak >nul
            curl -s -o nul http://127.0.0.1:11434/ >nul 2>&1
            if not errorlevel 1 set READY=1
        )
    )
    if !READY! == 0 (
        echo [WARNING] Ollama did not start in time. AI Copilot may be unavailable.
    ) else (
        echo Ollama is ready.
    )
) else (
    echo Ollama is already running.
)

:: Auto-pull the default model if it's not installed
set "MODEL=qwen3:1.7b"
ollama list 2>nul | findstr /i "qwen3" >nul 2>&1
if errorlevel 1 (
    echo Pulling AI model "%MODEL%" [first-time setup, ~1.3 GB download]...
    ollama pull %MODEL%
    if errorlevel 1 (
        echo [WARNING] Failed to pull model. AI Copilot may not work.
    ) else (
        echo Model ready.
    )
) else (
    echo Model %MODEL% is available.
)

:launch
echo [4/4] Launching Chat Insights at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
python server.py
pause
