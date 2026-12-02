"""Bulletproof single-window Windows launcher for Bilkod Studio (`baslat.bat` entrypoint).

- Starts backend and frontend DIRECTLY (no child cmd.exe windows, no shell, no quoting).
- Binds both child processes to a Windows Job Object so closing THIS single black
  window (the X button) or Ctrl+C kills both services without leaving ghosts.
- Waits until both ports really return HTTP 200, then opens the default browser.
- `--self-test` verifies both services, then cleanly shuts them down and exits 0.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"
VENV_PY = BACKEND_DIR / ".venv" / "Scripts" / "python.exe"

BACKEND_HEALTH = "http://127.0.0.1:8000/api/health"
FRONTEND_URL = "http://127.0.0.1:5173/"
BROWSER_URL = "http://localhost:5173"

# Processes we spawn, tracked for cleanup.
_children: list[subprocess.Popen] = []
_cleaned_up = False


# ---------------------------------------------------------------------------
# Windows Job Object: kill all children when this launcher process dies.
# ---------------------------------------------------------------------------
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JobObjectExtendedLimitInformation = 9
_job_handle = None


def _create_job_object():
    global _job_handle
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            return
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        kernel32.SetInformationJobObject(
            handle,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        _job_handle = handle
    except Exception:
        _job_handle = None


def _assign_to_job(proc: subprocess.Popen) -> None:
    if os.name != "nt" or _job_handle is None:
        return
    try:
        kernel32 = ctypes.windll.kernel32
        PROCESS_ALL_ACCESS = 0x1F0FFF
        hproc = kernel32.OpenProcess(PROCESS_ALL_ACCESS, False, proc.pid)
        if hproc:
            kernel32.AssignProcessToJobObject(_job_handle, hproc)
            kernel32.CloseHandle(hproc)
    except Exception:
        pass


def _cleanup() -> None:
    global _cleaned_up
    if _cleaned_up:
        return
    _cleaned_up = True
    for proc in _children:
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
    deadline = time.monotonic() + 5.0
    for proc in _children:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    # Closing the job handle kills anything still alive (KILL_ON_JOB_CLOSE).
    if _job_handle is not None:
        try:
            ctypes.windll.kernel32.CloseHandle(_job_handle)
        except Exception:
            pass


atexit.register(_cleanup)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def is_port_open(host: str, port: int) -> bool:
    for family, addr in ((socket.AF_INET, (host, port)), (socket.AF_INET6, ("::1", port, 0, 0))):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                s.settimeout(0.35)
                if s.connect_ex(addr) == 0:
                    return True
        except OSError:
            continue
    return False


def wait_http_ready(url: str, timeout_sec: float, watch: subprocess.Popen | None = None) -> bool:
    """Wait until `url` returns HTTP 200. If the watched child exits early, bail out."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if watch is not None and watch.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def open_browser_reliably(url: str) -> None:
    if hasattr(os, "startfile"):
        try:
            os.startfile(url)  # type: ignore[attr-defined]
            return
        except OSError:
            pass
    webbrowser.open(url, new=2)


def start_backend(py_exe: str) -> subprocess.Popen | None:
    if is_port_open("127.0.0.1", 8000):
        print("[1/2] AI ve Goruntu Servisi zaten aktif (http://127.0.0.1:8000).")
        return None
    print("[1/2] AI ve Goruntu Servisi baslatiliyor (http://127.0.0.1:8000)...")
    proc = subprocess.Popen([py_exe, "-m", "app.main"], cwd=str(BACKEND_DIR))
    _children.append(proc)
    _assign_to_job(proc)
    return proc


def start_frontend(py_exe: str) -> subprocess.Popen | None:
    if is_port_open("127.0.0.1", 5173):
        print("[2/2] Studyo Arayuzu zaten aktif (http://localhost:5173).")
        return None
    print("[2/2] Studyo Arayuzu baslatiliyor (http://localhost:5173)...")
    dist_index = FRONTEND_DIR / "dist" / "index.html"
    if not dist_index.exists():
        # Fresh clone from GitHub: install + build the UI once so the low-memory static server can be used.
        npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
        if npm_cmd:
            if not (FRONTEND_DIR / "node_modules").exists():
                print("    [Kurulum] Arayuz paketleri kuruluyor (yalnizca ilk sefer, birkac dakika surebilir)...")
                subprocess.run([npm_cmd, "install", "--no-audit", "--no-fund"], cwd=str(FRONTEND_DIR))
            print("    [Kurulum] Arayuz derleniyor (yalnizca ilk sefer)...")
            subprocess.run([npm_cmd, "run", "build"], cwd=str(FRONTEND_DIR))
    if dist_index.exists():
        args = [py_exe, str(BACKEND_DIR / "serve_frontend.py")]
        cwd = str(ROOT_DIR)
    else:
        npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
        if not npm_cmd:
            print("    [HATA] npm bulunamadi; arayuz baslatilamiyor.")
            return None
        args = [npm_cmd, "run", "dev", "--", "--port", "5173"]
        cwd = str(FRONTEND_DIR)
    proc = subprocess.Popen(args, cwd=cwd)
    _children.append(proc)
    _assign_to_job(proc)
    return proc


def report_early_exit(name: str, proc: subprocess.Popen | None) -> bool:
    if proc is not None and proc.poll() is not None:
        print(f"\n[HATA] {name} servisi erken kapandi (cikis kodu: {proc.returncode}).")
        return True
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    _create_job_object()
    py_exe = str(VENV_PY if VENV_PY.exists() else pathlib.Path(sys.executable))
    self_test = "--self-test" in sys.argv
    no_browser = "--no-browser" in sys.argv or self_test

    print("============================================================")
    print("   Bilkod Studio Baslatiliyor")
    print("============================================================\n")

    backend = start_backend(py_exe)
    frontend = start_frontend(py_exe)

    print("\nServislerin yanit vermesi bekleniyor...")
    backend_ok = wait_http_ready(BACKEND_HEALTH, timeout_sec=30.0, watch=backend)
    if not backend_ok and report_early_exit("Backend", backend):
        _cleanup()
        return 1

    frontend_ok = wait_http_ready(FRONTEND_URL, timeout_sec=60.0, watch=frontend)
    if not frontend_ok and report_early_exit("Arayuz", frontend):
        _cleanup()
        return 1

    if self_test:
        ok = backend_ok and frontend_ok
        print()
        print(f"   Backend (8000) : {'200 OK' if backend_ok else 'BASARISIZ'}")
        print(f"   Arayuz  (5173) : {'200 OK' if frontend_ok else 'BASARISIZ'}")
        _cleanup()
        print("\nSelf-test " + ("BASARILI." if ok else "BASARISIZ."))
        return 0 if ok else 1

    if not (backend_ok and frontend_ok):
        print("\n[Not] Servisler henuz hazir degil; tarayicida F5 ile yenileyebilirsiniz.")

    if not no_browser:
        print(f"\nTarayici aciliyor: {BROWSER_URL}")
        open_browser_reliably(BROWSER_URL)

    print("\n============================================================")
    print("  Uygulama calisiyor! Kapatmak icin bu pencereyi kapatabilir")
    print("  veya Ctrl+C tuslayabilirsiniz.")
    print("============================================================")

    # Stay on guard in this single window until closed / Ctrl+C.
    try:
        while True:
            time.sleep(0.5)
            for proc in _children:
                if proc.poll() is not None:
                    print(f"\n[HATA] Bir servis beklenmedik sekilde kapandi (cikis kodu: {proc.returncode}).")
                    _cleanup()
                    return 1
    except KeyboardInterrupt:
        print("\nKapatiliyor...")
        _cleanup()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
