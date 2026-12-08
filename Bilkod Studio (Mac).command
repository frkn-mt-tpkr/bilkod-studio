#!/bin/bash
# Bilkod Studio - macOS baslatici (Windows icin "Bilkod Studio (Windows).bat")
cd "$(dirname "$0")" || exit 1

if [ ! -x "backend/.venv/bin/python" ]; then
    if ! command -v python3 >/dev/null 2>&1; then
        echo "[HATA] Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.11+ kurun, sonra tekrar calistirin."
        read -r -p "Kapatmak icin Enter'a basin..." _
        exit 1
    fi
    echo "[Kurulum] Python sanal ortami hazirlaniyor - yalnizca ilk sefer..."
    python3 -m venv "backend/.venv" || exit 1
fi

if ! "backend/.venv/bin/python" -c "import fastapi, uvicorn, multipart, cv2, onnxruntime, numpy, PIL, pillow_heif" >/dev/null 2>&1; then
    echo "[Kurulum] Python paketleri kuruluyor - yalnizca ilk sefer, birkac dakika surebilir..."
    if ! "backend/.venv/bin/python" -m pip install --disable-pip-version-check -q -r "backend/requirements.txt"; then
        echo "[HATA] Python paketleri kurulamadi. Internet baglantinizi kontrol edip tekrar deneyin."
        read -r -p "Kapatmak icin Enter'a basin..." _
        exit 1
    fi
fi

if [ ! -f "frontend/dist/index.html" ] && ! command -v npm >/dev/null 2>&1; then
    echo "[HATA] Node.js bulunamadi. https://nodejs.org/ adresinden Node.js 18+ LTS kurun, sonra tekrar calistirin."
    read -r -p "Kapatmak icin Enter'a basin..." _
    exit 1
fi

exec "backend/.venv/bin/python" "backend/launcher.py" "$@"
