@echo off
cd /d "%~dp0"
title Bilkod Studio - Baslatici

rem --- Python kontrolu ---
set "PYEXE="
where python >nul 2>&1 && set "PYEXE=python"
if not defined PYEXE (
    where py >nul 2>&1 && set "PYEXE=py -3"
)
if not exist "backend\.venv\Scripts\python.exe" (
    if not defined PYEXE (
        echo [HATA] Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.11+ kurun.
        echo        Kurulumda "Add python.exe to PATH" kutusunu isaretleyin, sonra baslat.bat'i tekrar calistirin.
        pause
        exit /b 1
    )
    echo [Kurulum] Python sanal ortami hazirlaniyor - yalnizca ilk sefer...
    %PYEXE% -m venv "backend\.venv"
)

rem --- Python paketleri ---
"backend\.venv\Scripts\python.exe" -c "import fastapi, uvicorn, multipart, cv2, onnxruntime, numpy, PIL, pillow_heif" >nul 2>&1
if errorlevel 1 (
    echo [Kurulum] Python paketleri kuruluyor - yalnizca ilk sefer, birkac dakika surebilir...
    "backend\.venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r "backend\requirements.txt"
    if errorlevel 1 (
        echo [HATA] Python paketleri kurulamadi. Internet baglantinizi kontrol edip tekrar deneyin.
        pause
        exit /b 1
    )
)

rem --- Node.js kontrolu (arayuz ilk sefer derlenir) ---
if not exist "frontend\dist\index.html" (
    where npm >nul 2>&1
    if errorlevel 1 (
        echo [HATA] Node.js bulunamadi. https://nodejs.org/ adresinden Node.js 18+ LTS kurun, sonra tekrar calistirin.
        pause
        exit /b 1
    )
)

"backend\.venv\Scripts\python.exe" "backend\launcher.py" %*
exit /b 0
