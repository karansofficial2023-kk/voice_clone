# Stop Voice Clone Studio & Backend Engine
Write-Host "Stopping Voice Clone Studio (50001) and Backend (50000)..." -ForegroundColor Cyan
$connections = Get-NetTCPConnection -LocalPort 50000, 50001 -State Listen -ErrorAction SilentlyContinue
if ($connections) {
    foreach ($conn in $connections) {
        Write-Host "Killing process $($conn.OwningProcess) on port $($conn.LocalPort)..." -ForegroundColor Yellow
        Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
    }
    Write-Host "All UI services stopped successfully. VRAM released." -ForegroundColor Green
} else {
    Write-Host "No services running on ports 50000 or 50001." -ForegroundColor Green
}
