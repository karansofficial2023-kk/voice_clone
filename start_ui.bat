@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set ROOT_DIR=D:\AI\CosyVoice
set PYTHON_EXE=C:\Users\User\miniforge3\envs\cosyvoice2\python.exe
set PYTHONPATH=%ROOT_DIR%;%ROOT_DIR%\third_party\Matcha-TTS;%PYTHONPATH%

cd /d "%ROOT_DIR%"

echo [0/2] Cleaning up any old processes on ports 50000 and 50001...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":50000.*LISTENING"') do taskkill /f /pid %%a >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":50001.*LISTENING"') do taskkill /f /pid %%a >nul 2>&1

echo [1/2] Starting CosyVoice 2 Backend Engine on port 50000...
start "CosyVoice Backend (Port 50000)" "%PYTHON_EXE%" webui.py --port 50000

echo Waiting 15 seconds for backend models to load into GPU VRAM...
timeout /t 15 /nobreak > nul

echo [2/2] Starting Light-Blue Studio UI on port 50001...
start "Voice Clone Studio (Port 50001)" "%PYTHON_EXE%" webui_blue.py --port 50001 --backend_url http://127.0.0.1:50000

echo.
echo ==================================================
echo Voice Clone Studio is starting!
echo Access Studio UI at:    http://127.0.0.1:50001/
echo Access Classic Backend: http://127.0.0.1:50000/
echo ==================================================
