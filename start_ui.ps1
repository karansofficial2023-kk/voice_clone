# Launcher script for Voice Clone Studio & CosyVoice 2 Backend
$env:PYTHONIOENCODING = "utf-8"
$rootDir = "D:\AI\CosyVoice"
$pythonExe = "C:\Users\User\miniforge3\envs\cosyvoice2\python.exe"
$env:PYTHONPATH = "$rootDir;$rootDir\third_party\Matcha-TTS;" + $env:PYTHONPATH

Set-Location $rootDir

Write-Host "Checking if ports 50000/50001 are already in use..." -ForegroundColor Cyan
$existing = Get-NetTCPConnection -LocalPort 50000, 50001 -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "Warning: Ports already in use by process IDs: $($existing.OwningProcess -join ', ')" -ForegroundColor Yellow
}

Write-Host "[1/2] Starting Backend Engine on port 50000..." -ForegroundColor Green
$backendProc = Start-Process -FilePath $pythonExe -ArgumentList "webui.py --port 50000" -WorkingDirectory $rootDir -PassThru

Write-Host "Waiting for backend engine to become ready..." -ForegroundColor Cyan
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 2
    $conn = Get-NetTCPConnection -LocalPort 50000 -State Listen -ErrorAction SilentlyContinue
    if ($conn) {
        $ready = $true
        break
    }
}

if ($ready) {
    Write-Host "Backend is live on port 50000!" -ForegroundColor Green
} else {
    Write-Host "Backend is still initializing, proceeding to launch UI..." -ForegroundColor Yellow
}

Write-Host "[2/2] Starting Light-Blue Studio UI on port 50001..." -ForegroundColor Green
$uiProc = Start-Process -FilePath $pythonExe -ArgumentList "webui_blue.py --port 50001 --backend_url http://127.0.0.1:50000" -WorkingDirectory $rootDir -PassThru

Write-Host "`n==================================================" -ForegroundColor Cyan
Write-Host "Voice Clone Studio: http://127.0.0.1:50001/" -ForegroundColor White
Write-Host "Classic Backend UI: http://127.0.0.1:50000/" -ForegroundColor White
Write-Host "==================================================" -ForegroundColor Cyan
