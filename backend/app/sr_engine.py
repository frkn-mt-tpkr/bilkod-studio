"""
Super-resolution engine: 4xRealWebPhoto v4 DAT-2 (Philip Hofmann, CC-BY-4.0) on ONNX Runtime.

- Uses the graphics card through DirectML when it works, and falls back to the processor automatically
  (also in the middle of a photo if the GPU is lost or runs out of memory).
- Streams the image tile by tile so any photo size works in little RAM.
- NEVER skips: when memory runs out it waits (with a visible status) and retries until it succeeds or the user
  cancels.
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    import onnxruntime as ort  # type: ignore

    HAS_ORT = True
except ImportError:  # pragma: no cover
    ort = None  # type: ignore
    HAS_ORT = False

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SR_MODEL = MODELS_DIR / "4xRealWebPhoto_v4_dat2.onnx"
SR_URL = "https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2/resolve/main/4xRealWebPhoto_v4_fp32_opset17.onnx"
NATIVE = 4
TILE = int(os.environ.get("LOKAL_SR_TILE", "96"))  # model input size on the processor (source pixels)
# On the graphics card every tile must finish well under Windows' 2-second GPU watchdog (TDR). A 96 px tile takes
# ~1.9 s on an MX330 and, with other apps using the card, crossed the limit -> "GPU is lost" / 887A0006 until reboot.
# 64 px takes ~1.1 s.
GPU_TILE = int(os.environ.get("LOKAL_GPU_TILE", "64"))
PAD = 10  # context around each tile that is thrown away (avoids seams)
ORT_THREADS = int(os.environ.get("LOKAL_ORT_THREADS", str(max(2, (os.cpu_count() or 4) // 2))))
DEVICE = os.environ.get("LOKAL_DEVICE", "auto").lower()  # auto | gpu | cpu
# Processor helping the graphics card. Off by default: measured SLOWER on the 8 GB / MX330 reference laptop
# (second model copy causes memory pressure). Set LOKAL_PARALLEL=1 on PCs with plenty of RAM.
PARALLEL = os.environ.get("LOKAL_PARALLEL", "0") == "1"
HELPER_MIN_FREE_BYTES = int(float(os.environ.get("LOKAL_HELPER_MIN_FREE_GB", "2.0")) * 1024**3)
GPU_STALL_SECONDS = float(os.environ.get("LOKAL_GPU_STALL_SECONDS", "120"))
GPU_MEMORY_RETRIES = 4  # waits of 10, 20, 30, 40 s on the card before falling back to the processor

Status = Callable[[str], None]
Check = Callable[[], None]


def describe(exc: BaseException) -> str:
    """Readable error text. DirectML errors carry the Windows message in the system language (cp1254 on Turkish
    Windows); onnxruntime fails to decode them and raises UnicodeDecodeError instead, hiding the real cause."""
    if isinstance(exc, UnicodeDecodeError):
        raw = bytes(exc.object)
        return raw.decode("mbcs" if os.name == "nt" else "latin-1", errors="replace")
    return str(exc)


def is_memory_error(exc: BaseException) -> bool:
    msg = describe(exc).lower()
    return (
        isinstance(exc, MemoryError)
        or "alloc" in msg
        or "memory" in msg
        or "bellek" in msg
        or "8007000e" in msg
    )


def is_gpu_gone(exc: BaseException) -> bool:
    """Device removed / hung / reset / unsupported: the card cannot be used for this photo."""
    msg = describe(exc).lower()
    return any(code in msg for code in ("887a0004", "887a0005", "887a0006", "887a0007", "887a0020"))


def wait_with_status(seconds: int, text: str, status: Status, check: Check) -> None:
    for remaining in range(seconds, 0, -1):
        check()
        status(f"{text} {remaining} sn sonra tekrar denenecek (işlem atlanmıyor).")
        time.sleep(1.0)


def free_commit_bytes() -> Optional[int]:
    """Free commit memory on Windows (None elsewhere or if it cannot be read)."""
    if os.name != "nt":
        return None
    import ctypes

    class _MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong)
            for n in ("totalPhys", "availPhys", "totalPage", "availPage", "totalVirt", "availVirt", "availExt")
        ]

    st = _MemStatus()
    st.dwLength = ctypes.sizeof(_MemStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return int(st.availPage)


LINUX_GPU_PROVIDERS = ("CUDAExecutionProvider", "ROCMExecutionProvider", "MIGraphXExecutionProvider")


def _linux_gpu_provider() -> str:
    """Linux only: NVIDIA (CUDA, onnxruntime-gpu package) or AMD (ROCm / MIGraphX builds), whichever is installed."""
    avail = ort.get_available_providers() if HAS_ORT else []
    return next((p for p in LINUX_GPU_PROVIDERS if p in avail), LINUX_GPU_PROVIDERS[0])


# Graphics provider per system. Windows: DirectML (any DirectX 12 card). macOS: Core ML (Apple chip GPU /
# Neural Engine; the standard onnxruntime package for Mac contains it). Linux: CUDA / ROCm when that onnxruntime
# build is installed, otherwise the processor.
if sys.platform == "win32":
    GPU_PROVIDER = "DmlExecutionProvider"
elif sys.platform == "darwin":
    GPU_PROVIDER = "CoreMLExecutionProvider"
else:
    GPU_PROVIDER = _linux_gpu_provider()


def gpu_available() -> bool:
    return HAS_ORT and DEVICE != "cpu" and GPU_PROVIDER in ort.get_available_providers()


def make_session(model_path: Path, use_gpu: bool):
    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.enable_cpu_mem_arena = False
    so.intra_op_num_threads = ORT_THREADS
    so.log_severity_level = 3
    if use_gpu and gpu_available() and GPU_PROVIDER == "CoreMLExecutionProvider":
        return _make_coreml_session(model_path, so)
    if use_gpu and gpu_available() and GPU_PROVIDER in LINUX_GPU_PROVIDERS:
        return _make_linux_gpu_session(model_path, so)
    if use_gpu and gpu_available():
        providers = [
            ("DmlExecutionProvider", {"performance_preference": "high_performance", "device_filter": "gpu"}),
            "CPUExecutionProvider",
        ]
        try:
            # enable_fallback=0: no silent switch to the CPU behind our back, we handle and show it ourselves
            return ort.InferenceSession(str(model_path), sess_options=so, providers=providers, enable_fallback=0)
        except UnicodeDecodeError as exc:
            # Localised DirectML error that onnxruntime cannot decode: re-raise it readable
            raise RuntimeError(f"Ekran kartı (DirectML) başlatılamadı: {describe(exc)[-300:]}") from None
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def _make_coreml_session(model_path: Path, so):
    """macOS only (never reached on Windows). Newer onnxruntime takes options, older ones only the name."""
    for provider in (("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}), "CoreMLExecutionProvider"):
        try:
            return ort.InferenceSession(str(model_path), sess_options=so, providers=[provider, "CPUExecutionProvider"])
        except Exception:
            continue
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def _make_linux_gpu_session(model_path: Path, so):
    """Linux only (never reached on Windows/macOS). A missing CUDA/ROCm library falls back to the processor;
    the caller sees that in sess.get_providers() and reports it."""
    try:
        if GPU_PROVIDER == "CUDAExecutionProvider" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # CUDA/cuDNN that came with pip (onnxruntime-gpu[cuda,cudnn]), no system CUDA needed
        return ort.InferenceSession(str(model_path), sess_options=so, providers=[GPU_PROVIDER, "CPUExecutionProvider"])
    except Exception:
        return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


# Starting guesses before the first photo on a computer (seconds per 64 px tile on the graphics card, 96 px on
# the processor): DirectML measured on an MX330, CUDA/ROCm/Core ML are much faster cards on average.
_DEFAULT_SPEED = {
    "gpu": {"DmlExecutionProvider": 1.15, "CoreMLExecutionProvider": 0.5}.get(GPU_PROVIDER, 0.2),
    "cpu": 8.0,
}
SPEED_FILE = Path(__file__).resolve().parent.parent / ".bilkod_speed.json"


def _speed_key() -> str:
    import platform

    return f"{sys.platform}|{platform.node()}|{GPU_PROVIDER}"


def _load_speed() -> dict:
    import json

    try:
        return dict(json.loads(SPEED_FILE.read_text(encoding="utf-8")).get(_speed_key(), {}))
    except Exception:
        return {}


def _save_speed(values: dict) -> None:
    import json

    try:
        data = json.loads(SPEED_FILE.read_text(encoding="utf-8")) if SPEED_FILE.exists() else {}
        data[_speed_key()] = {k: round(float(v), 4) for k, v in values.items()}
        SPEED_FILE.write_text(json.dumps(data, indent=1), encoding="utf-8")
    except Exception:
        pass


class _Job:
    """Shared tile queue for the parallel workers."""

    def __init__(self, tiles: list) -> None:
        self.pending = deque(tiles)
        self.total = len(tiles)
        self.done: set = set()
        self.by_device = {"gpu": 0, "cpu": 0}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error: Optional[BaseException] = None
        self.gpu_tile = None  # (tile, started_at) while the graphics card works on it
        self.memory_wait = False

    def take(self):
        with self.lock:
            return self.pending.popleft() if self.pending else None

    def give_back(self, tile) -> None:
        with self.lock:
            if tile not in self.done:
                self.pending.appendleft(tile)

    def finished(self) -> bool:
        return len(self.done) >= self.total


class Upscaler:
    """
    DAT-2 tiles are shared between the graphics card and (when there is enough free memory) the processor, which
    work at the same time. If the card fails, hangs or is lost, the processor finishes the photo on its own.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gpu_broken = False
        self.last_device = "CPU"
        self.device_name = "CPU"
        self.gpu_error = ""
        # measured seconds per tile, remembered per computer and graphics provider (a folder copied to another
        # computer does not take the old computer's speed along)
        self.sec_per_tile = dict(_DEFAULT_SPEED)
        self._speed_measured = {"gpu": False, "cpu": False}
        saved = _load_speed()
        for kind in ("gpu", "cpu"):
            if isinstance(saved.get(kind), (int, float)) and 0.01 < saved[kind] < 120:
                self.sec_per_tile[kind] = float(saved[kind])
                self._speed_measured[kind] = True

    def speed_known(self) -> bool:
        """True once a photo was measured on this computer with the device that will be used."""
        return self._speed_measured["gpu" if self.gpu_usable() else "cpu"]

    def expected_sec_per_tile(self) -> float:
        return self.sec_per_tile["gpu" if self.gpu_usable() else "cpu"]

    def _learn_speed(self, kind: str, rate: float) -> None:
        # first real measurement on this computer replaces the guess, later ones are averaged
        old = self.sec_per_tile[kind]
        self.sec_per_tile[kind] = rate if not self._speed_measured[kind] else 0.5 * old + 0.5 * rate
        self._speed_measured[kind] = True
        _save_speed(self.sec_per_tile)

    def ensure_model(self, status: Status) -> None:
        """The 49 MB model ships with the repository; download it from the author only if it is missing."""
        if SR_MODEL.exists():
            return
        import urllib.request

        status("Netleştirme modeli indiriliyor (yalnızca ilk sefer, 49 MB)...")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = SR_MODEL.with_suffix(".tmp")
        req = urllib.request.Request(SR_URL, headers={"User-Agent": "BilkodStudio/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        tmp.replace(SR_MODEL)

    # ---- devices -------------------------------------------------------------------------------------------
    def _new_session(self, kind: str):
        sess = make_session(SR_MODEL, use_gpu=(kind == "gpu"))
        if kind == "gpu" and sess.get_providers()[0] != GPU_PROVIDER:
            raise RuntimeError("ekran kartı başlatılamadı")
        return sess

    def gpu_usable(self) -> bool:
        return gpu_available() and not self._gpu_broken

    def helper_allowed(self) -> bool:
        """Let the processor help the graphics card only if there is enough free memory for a second copy."""
        if not PARALLEL:
            return False
        free = free_commit_bytes()
        return free is None or free >= HELPER_MIN_FREE_BYTES

    def release(self) -> None:
        gc.collect()

    # ---- workers -------------------------------------------------------------------------------------------
    def _worker(self, kind: str, job: _Job, compose, helper: bool) -> None:
        session = None
        attempt = 0
        while not job.stop.is_set() and not job.finished():
            if kind == "gpu" and self._gpu_broken:
                return
            tile = job.take()
            if tile is None:
                time.sleep(0.05)
                continue
            try:
                if session is None:
                    session = self._new_session(kind)
                if kind == "gpu":
                    job.gpu_tile = (tile, time.monotonic())
                y = session.run(None, {"input": compose.input(tile)})[0]
                if not np.isfinite(y).all():
                    raise RuntimeError("model çıktısı geçersiz (NaN)")
                with job.lock:
                    if tile not in job.done and not job.stop.is_set():
                        compose.write(tile, y[0])
                        job.done.add(tile)
                        job.by_device[kind] += 1
                job.memory_wait = False
                attempt = 0
            except Exception as exc:
                session = None
                gc.collect()
                job.give_back(tile)
                if kind == "gpu":
                    text = describe(exc)[-300:]
                    if is_memory_error(exc) and not is_gpu_gone(exc) and attempt < GPU_MEMORY_RETRIES:
                        # Card is fine but memory is short right now: wait and retry ON THE CARD (it is several
                        # times faster than the processor), instead of switching for the whole photo.
                        attempt += 1
                        job.memory_wait = True
                        for _ in range(10 * 10 * attempt):
                            if job.stop.is_set():
                                return
                            time.sleep(0.1)
                        continue
                    self._gpu_broken = True  # processor takes over (supervisor starts it if needed)
                    self.gpu_error = text
                    print(f"[Ekran karti] kullanilamadi, islemciye geciliyor: {text.encode('ascii', 'replace').decode()}", flush=True)
                    return
                if not is_memory_error(exc):
                    job.error = exc
                    return
                if helper:
                    return  # the graphics card keeps going; the tile is back in the queue
                # Only worker left and out of memory: WAIT and retry the same tile, never skip it
                attempt += 1
                job.memory_wait = True
                for _ in range(min(60, 10 * attempt) * 10):
                    if job.stop.is_set():
                        return
                    time.sleep(0.1)
            finally:
                if kind == "gpu":
                    job.gpu_tile = None

    def tile_count(self, h: int, w: int) -> int:
        """How many model runs a photo of h x w source pixels needs on the device that will be used."""
        core = (GPU_TILE if self.gpu_usable() else TILE) - 2 * PAD
        return -(-h // core) * -(-w // core)

    def upscale(
        self,
        rgb_u8: np.ndarray,
        scale: int,
        progress: Callable[[int, int], None],
        status: Status,
        check: Check,
    ) -> np.ndarray:
        """Return `rgb_u8` enlarged `scale` times (1, 2 or 4) with all detail coming from the 4x model."""
        with self._lock:
            self.ensure_model(status)
            self._gpu_broken = False
            self.gpu_error = ""
            compose = _Composer(rgb_u8, scale, GPU_TILE if self.gpu_usable() else TILE)
            job = _Job(compose.tiles)
            threads: dict[str, threading.Thread] = {}

            def start(kind: str, helper: bool) -> None:
                t = threading.Thread(target=self._worker, args=(kind, job, compose, helper), daemon=True)
                threads[kind] = t
                t.start()

            if self.gpu_usable():
                start("gpu", False)
                if len(compose.tiles) > 1 and self.helper_allowed():
                    start("cpu", True)
            else:
                start("cpu", False)

            shown = -1
            warned = False
            first_done_at = None
            try:
                while not job.finished():
                    check()
                    if job.error is not None:
                        raise job.error
                    running = job.gpu_tile
                    if running and time.monotonic() - running[1] > GPU_STALL_SECONDS:
                        # The card stopped answering (lost device): abandon that thread, redo the tile on the CPU
                        self._gpu_broken = True
                        self.gpu_error = "ekran kartı yanıt vermedi"
                        job.gpu_tile = None
                        job.give_back(running[0])
                        threads.pop("gpu", None)
                    cpu = threads.get("cpu")
                    gpu = threads.get("gpu")
                    gpu_alive = gpu is not None and gpu.is_alive() and not self._gpu_broken
                    if not gpu_alive and (cpu is None or not cpu.is_alive()):
                        start("cpu", False)
                    if self._gpu_broken and not warned:
                        warned = True
                        status("Ekran kartı yanıt vermiyor, işlemciyle devam ediliyor...")
                    if job.memory_wait:
                        status("Bellek yetersiz, boşalması bekleniyor (işlem atlanmıyor)...")
                    if len(job.done) != shown:
                        shown = len(job.done)
                        if shown and first_done_at is None:
                            first_done_at = (time.monotonic(), shown)
                        both = gpu_alive and threads.get("cpu") is not None and threads["cpu"].is_alive()
                        self.device_name = "GPU+CPU" if both else ("GPU" if gpu_alive else "CPU")
                        if shown:
                            progress(shown, job.total)
                    time.sleep(0.1)
                progress(job.total, job.total)
                if first_done_at is not None and job.total - first_done_at[1] >= 6:
                    # remember the real speed (first tile left out: it includes warming up the model)
                    rate = (time.monotonic() - first_done_at[0]) / (job.total - first_done_at[1])
                    kind = "gpu" if job.by_device["gpu"] and not self._gpu_broken else "cpu"
                    self._learn_speed(kind, rate)
            finally:
                with job.lock:
                    job.stop.set()
                for t in threads.values():
                    t.join(timeout=30)
            used = [name.upper() for name in ("gpu", "cpu") if job.by_device[name]]
            self.last_device = "+".join(used) or "CPU"
            if self._gpu_broken and "GPU" not in self.last_device:
                self.last_device += " - ekran karti kullanilamadi"  # ASCII: goes into an HTTP header
            return compose.out


class _Composer:
    """Cuts constant-size input tiles with context and writes the upscaled centre back into the output."""

    def __init__(self, rgb_u8: np.ndarray, scale: int, tile: int = TILE) -> None:
        self.scale = scale
        self.tile = tile
        self.h, self.w = rgb_u8.shape[:2]
        self.core = tile - 2 * PAD
        self.tiles = [(y, x) for y in range(0, self.h, self.core) for x in range(0, self.w, self.core)]
        self.out = np.empty((self.h * scale, self.w * scale, 3), dtype=np.uint8)
        self.src = np.pad(rgb_u8, ((PAD, tile), (PAD, tile), (0, 0)), mode="symmetric")

    def input(self, tile) -> np.ndarray:
        y0, x0 = tile
        part = self.src[y0 : y0 + self.tile, x0 : x0 + self.tile]
        return np.ascontiguousarray(part.transpose(2, 0, 1)[None]).astype(np.float32) / 255.0

    def write(self, tile, chw: np.ndarray) -> None:
        y0, x0 = tile
        s = self.scale
        ch, cw = min(self.core, self.h - y0), min(self.core, self.w - x0)
        part = chw.transpose(1, 2, 0)[PAD * NATIVE : (PAD + ch) * NATIVE, PAD * NATIVE : (PAD + cw) * NATIVE]
        part = np.clip(part * 255.0 + 0.5, 0, 255).astype(np.uint8)
        if s != NATIVE:
            part = cv2.resize(part, (cw * s, ch * s), interpolation=cv2.INTER_AREA)
        self.out[y0 * s : (y0 + ch) * s, x0 * s : (x0 + cw) * s] = part


upscaler = Upscaler()
