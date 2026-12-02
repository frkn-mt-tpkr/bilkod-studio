@echo off
cd /d "%~dp0"
title Bilkod Studio - Kapat

echo ============================================================
echo    Bilkod Studio Servisleri Kapatiliyor...
echo ============================================================

for %%P in (8000 5173) do (
    for /f "tokens=5" %%A in ('netstat -ano ^| findstr ":%%P " ^| findstr "LISTENING"') do (
        if not "%%A"=="0" (
            echo Port %%P uzerindeki servis durduruluyor ^(PID: %%A^)...
            taskkill /F /T /PID %%A >nul 2>&1
        )
    )
)

taskkill /F /FI "WINDOWTITLE eq Bilkod Studio*" >nul 2>&1

echo.
echo Tum Bilkod Studio servisleri kapatildi.
timeout /t 2 >nul
exit /b 0
