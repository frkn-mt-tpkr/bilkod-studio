#!/bin/bash
# Bilkod Studio - Linux baslatici (Windows: "Bilkod Studio (Windows).bat", Mac: "Bilkod Studio (Mac).command")
# Calistirma: terminalde  ./"Bilkod Studio (Linux).sh"
cd "$(dirname "$0")" || exit 1

pause_exit() {
    read -r -p "Kapatmak icin Enter'a basin..." _
    exit 1
}

if [ ! -x "backend/.venv-linux/bin/python" ]; then
    if ! command -v python3 >/dev/null 2>&1; then
        echo "[HATA] Python bulunamadi. Python 3.11+ kurun (Ubuntu/Debian: sudo apt install python3 python3-venv), sonra tekrar calistirin."
        pause_exit
    fi
    echo "[Kurulum] Python sanal ortami hazirlaniyor - yalnizca ilk sefer..."
    if ! python3 -m venv "backend/.venv-linux"; then
        rm -rf "backend/.venv-linux"
        echo "[HATA] Sanal ortam kurulamadi. Ubuntu/Debian'da once: sudo apt install python3-venv"
        pause_exit
    fi
fi

PY="backend/.venv-linux/bin/python"

if ! "$PY" -c "import fastapi, uvicorn, multipart, cv2, onnxruntime, numpy, PIL, pillow_heif" >/dev/null 2>&1; then
    echo "[Kurulum] Python paketleri kuruluyor - yalnizca ilk sefer, birkac dakika surebilir..."
    if ! "$PY" -m pip install --disable-pip-version-check -q -r "backend/requirements.txt"; then
        echo "[HATA] Python paketleri kurulamadi. Internet baglantinizi kontrol edip tekrar deneyin."
        pause_exit
    fi
fi

# NVIDIA ekran karti (surucusu kurulu, nvidia-smi calisiyor) varsa GPU surumu kurulur. CUDA/cuDNN kutuphaneleri
# pip ile birlikte gelir (sistemde CUDA kurulu olmasi gerekmez). Olmazsa islemciyle devam edilir.
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    # CUDA provider listed AND its CUDA/cuDNN libraries present (an older onnxruntime-gpu without them falls back to CPU)
    if ! "$PY" -c "import importlib.util as u, onnxruntime as o, sys; ok = 'CUDAExecutionProvider' in o.get_available_providers() and u.find_spec('nvidia.cudnn') and u.find_spec('nvidia.cuda_runtime'); sys.exit(0 if ok else 1)" >/dev/null 2>&1; then
        echo "[Kurulum] NVIDIA ekran karti bulundu, GPU destegi kuruluyor (~1 GB, yalnizca ilk sefer)..."
        if "$PY" -m pip install --disable-pip-version-check -q "onnxruntime-gpu[cuda,cudnn]>=1.22"; then
            "$PY" -m pip uninstall -y -q onnxruntime >/dev/null 2>&1
            "$PY" -m pip install --disable-pip-version-check -q --force-reinstall --no-deps "onnxruntime-gpu>=1.22" >/dev/null 2>&1
        else
            echo "[Not] GPU destegi kurulamadi, islemci kullanilacak."
        fi
    fi
else
    if command -v lspci >/dev/null 2>&1 && lspci | grep -qi nvidia; then
        echo "[Not] NVIDIA ekran karti var ama surucusu calismiyor (nvidia-smi yok/hata). Islemci kullanilacak."
        echo "      Ubuntu: sudo ubuntu-drivers install  (sonra bilgisayari yeniden baslatin)"
    fi
fi

if [ ! -f "frontend/dist/index.html" ] && ! command -v npm >/dev/null 2>&1; then
    echo "[HATA] Node.js bulunamadi. Node.js 18+ LTS kurun (https://nodejs.org/ veya sudo apt install nodejs npm), sonra tekrar calistirin."
    pause_exit
fi

exec "$PY" "backend/launcher.py" "$@"
