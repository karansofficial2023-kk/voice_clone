@echo off
chcp 65001 > nul
echo Stopping Voice Clone Studio and CosyVoice Backend...

for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":50000.*LISTENING"') do (
    echo Terminating backend process on port 50000 (PID: %%a)...
    taskkill /f /pid %%a >nul 2>&1
)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":50001.*LISTENING"') do (
    echo Terminating Blue UI process on port 50001 (PID: %%a)...
    taskkill /f /pid %%a >nul 2>&1
)

echo.
echo All UI services and ports 50000 / 50001 have been stopped.
echo GPU VRAM has been released.
timeout /t 3 /nobreak > nul
