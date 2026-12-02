"""
Dedicated blind face restoration (GFPGAN v1.4 ONNX) for blurry human faces.

Real-ESRGAN `general-x4v3` is a generic upscaler: it cannot re-draw eyes, lashes, lips or hair that are lost
in a blurry face. This module:
1. Finds 5-point face landmarks with the existing OpenCV YuNet detector (eyes, nose tip, mouth corners).
2. Aligns each face to the FFHQ template (similarity transform) and restores it with a face prior model.
3. Warps the restored face back with a feathered mask and blends it in with a naturalness-controlled strength.

Memory policy (8 GB laptops with little free commit): the ONNX session is created lazily only when a face is
present and released right after the photo (set `LOKAL_FACE_KEEP=1` to keep it cached).
Set `LOKAL_FACE_RESTORE=0` to disable the whole step.
"""

from __future__ import annotations

import gc
import os
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:  # pragma: no cover - cv2 is a hard dependency of the studio
    cv2 = None  # type: ignore
    HAS_CV2 = False

try:
    import onnxruntime as ort  # type: ignore

    HAS_ORT = True
except ImportError:  # pragma: no cover
    ort = None  # type: ignore
    HAS_ORT = False

from .model_manager import MODELS_DIR, ORT_THREADS
from .vision_ops import _YUNET_LOCK, _get_yunet_detector

# FFHQ 5-point alignment template for a 512x512 face crop (GFPGAN / facexlib convention)
FFHQ_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

# Faces whose inter-ocular distance (output px) is below this are too small to benefit / risk artefacts.
MIN_EYE_DIST_PX = 14.0
MAX_FACES = 8
# Soft per-pixel limit (0-255 levels) on how far the restored face may move away from the input.
MAX_FACE_CHANGE = float(os.environ.get("LOKAL_FACE_MAX_CHANGE", "24"))
FACE_RESTORE_ENABLED = os.environ.get("LOKAL_FACE_RESTORE", "1") != "0"
KEEP_SESSION = os.environ.get("LOKAL_FACE_KEEP", "0") == "1"

_lock = threading.Lock()
_cached: Optional[tuple[str, object, int]] = None  # (model_name, session, input_size)


def find_face_model(models_dir: Path = MODELS_DIR) -> Optional[Path]:
    """Locate `gfpgan_1.4.onnx` in `backend/models/`."""
    if not models_dir.exists():
        return None
    target = models_dir / "gfpgan_1.4.onnx"
    if target.exists():
        return target
    for p in sorted(models_dir.glob("gfpgan*.onnx")):
        return p
    return None


# The face model is obtained ONLY from TencentARC's official GitHub Release (GFPGANv1.4.pth) by the user's own
# machine. Bilkod Studio does not redistribute it. Because the app runs on ONNX Runtime, the .pth is converted to
# ONNX once, locally, in a temporary PyTorch (CPU) environment that is deleted afterwards.
OFFICIAL_PTH_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
OFFICIAL_PTH_SIZE = 348_632_874
AUTO_DOWNLOAD = os.environ.get("LOKAL_FACE_AUTO_DOWNLOAD", "1") != "0"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cpu"
_BACKEND_DIR = Path(__file__).resolve().parent.parent
_CONVERT_VENV = _BACKEND_DIR / ".gfpgan-convert"
_EXPORTER = _BACKEND_DIR / "tools" / "gfpgan_export.py"
_prepare_failed = False
last_prepare_error = ""
FIRST_RUN_PREFIX = "Yüz onarım modeli ilk kez hazırlanıyor"


def _say(progress, msg: str) -> None:
    if progress is not None:
        try:
            progress(msg)
        except Exception:
            pass


def _download_official_pth(progress) -> Path:
    import urllib.request

    pth = MODELS_DIR / "GFPGANv1.4.pth"
    if pth.exists() and pth.stat().st_size == OFFICIAL_PTH_SIZE:
        return pth
    tmp = MODELS_DIR / ".GFPGANv1.4.pth.tmp"
    req = urllib.request.Request(OFFICIAL_PTH_URL, headers={"User-Agent": "BilkodStudio/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or OFFICIAL_PTH_SIZE)
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if done % (16 * 1024 * 1024) < 1024 * 1024:
                _say(progress, f"Yüz onarım modeli ilk kez hazırlanıyor — 1/3 TencentARC'tan indiriliyor: {done >> 20}/{total >> 20} MB")
    if tmp.stat().st_size != OFFICIAL_PTH_SIZE:
        tmp.unlink()
        raise IOError("GFPGAN indirmesi eksik kaldı")
    tmp.replace(pth)
    return pth


def _convert_python(progress) -> str:
    """Temporary venv with CPU PyTorch, used only for the one-time conversion."""
    import subprocess

    py = _CONVERT_VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        _say(progress, "Yüz onarım modeli ilk kez hazırlanıyor — 2/3 dönüştürücü kuruluyor...")
        subprocess.run([sys.executable, "-m", "venv", str(_CONVERT_VENV)], check=True)
    ok = subprocess.run([str(py), "-c", "import torch, onnx"], capture_output=True).returncode == 0
    if not ok:
        _say(progress, "Yüz onarım modeli ilk kez hazırlanıyor — 2/3 geçici PyTorch kuruluyor (~200 MB)...")
        subprocess.run(
            [str(py), "-m", "pip", "install", "-q", "--disable-pip-version-check", "torch", "--index-url", TORCH_INDEX_URL],
            check=True,
        )
        subprocess.run([str(py), "-m", "pip", "install", "-q", "--disable-pip-version-check", "onnx"], check=True)
    return str(py)


def ensure_model(progress=None) -> bool:
    """
    Make sure `gfpgan_1.4.onnx` exists. First time only: download the official GFPGANv1.4.pth from TencentARC,
    convert it to ONNX locally, verify it, then delete the .pth and the temporary PyTorch environment.
    `progress(message)` receives Turkish status text. Returns True when the model is ready.
    """
    global _prepare_failed, last_prepare_error
    if find_face_model() is not None:
        return True
    if not (FACE_RESTORE_ENABLED and AUTO_DOWNLOAD) or _prepare_failed:
        return False
    import shutil
    import subprocess

    target = MODELS_DIR / "gfpgan_1.4.onnx"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _say(progress, f"{FIRST_RUN_PREFIX} — başlıyor...")
    try:
        pth = _download_official_pth(progress)
        py = _convert_python(progress)
        # The one-time conversion needs ~1-1.5 GB RAM. On a busy 8 GB PC retry with waits instead of giving up.
        import time as _time

        for attempt in range(1, 5):
            _say(progress, f"Yüz onarım modeli ilk kez hazırlanıyor — 3/3 dönüştürülüyor (1-3 dk, deneme {attempt}/4)...")
            r = subprocess.run([py, str(_EXPORTER), str(pth), str(target)], capture_output=True, text=True)
            if r.returncode == 0 and target.exists():
                break
            low_mem = "alloc" in (r.stderr or "").lower() or "memory" in (r.stderr or "").lower()
            if not low_mem or attempt == 4:
                break
            for remaining in range(30 * attempt, 0, -1):
                _say(progress, f"Yüz onarım modeli ilk kez hazırlanıyor — bellek yetersiz, {remaining} sn sonra tekrar denenecek. Diğer programları kapatmak hızlandırır.")
                _time.sleep(1.0)
        if r.returncode != 0 or not target.exists():
            # Keep only the last meaningful line (warnings are noise)
            lines = [ln for ln in (r.stderr or r.stdout or "").splitlines() if ln.strip() and "Warning" not in ln]
            raise RuntimeError(lines[-1][-300:] if lines else "dönüştürme başarısız")
        ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])  # sanity check
        try:
            pth.unlink()
        except OSError:
            pass
        shutil.rmtree(_CONVERT_VENV, ignore_errors=True)
        return True
    except Exception as exc:
        _prepare_failed = True
        last_prepare_error = str(exc)[-300:]
        try:
            (MODELS_DIR / "gfpgan_prepare_error.log").write_text(repr(exc), encoding="utf-8")
        except OSError:
            pass
        for leftover in (target, target.with_name(target.name + ".data")):
            try:
                if leftover.exists():
                    leftover.unlink()
            except OSError:
                pass
        return False


def is_available() -> bool:
    return FACE_RESTORE_ENABLED and HAS_CV2 and HAS_ORT and find_face_model() is not None


# GFPGAN needs ~0.6 GB commit while loaded (peak ~0.9 GB). Skip the optional step instead of risking an
# out-of-memory crash of the whole backend when the PC is already short on memory.
MIN_FREE_COMMIT_BYTES = int(float(os.environ.get("LOKAL_FACE_MIN_FREE_GB", "0.8")) * 1024**3)


def has_enough_memory() -> bool:
    if _cached is not None or os.name != "nt":
        return True
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return True
        return int(st.ullAvailPageFile) >= MIN_FREE_COMMIT_BYTES
    except Exception:
        return True


def _get_session() -> Optional[tuple[str, object, int]]:
    global _cached
    if _cached is not None:
        return _cached
    path = find_face_model()
    if path is None or not HAS_ORT:
        return None
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False
    opts.intra_op_num_threads = ORT_THREADS
    # Full graph fusion buys no speed here but adds ~80 MB peak commit on this 340 MB model.
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    shape = sess.get_inputs()[0].shape
    size = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 512
    _cached = (path.name, sess, size)
    return _cached


def release_session() -> None:
    global _cached
    if KEEP_SESSION:
        return
    with _lock:
        _cached = None
    gc.collect()


def _plausible_face(lm: np.ndarray, w: int, h: int) -> bool:
    """Reject false positives (hands, phones, patterns): all 5 points inside the frame and a sane layout
    (nose between the eyes horizontally, mouth below the eyes)."""
    if np.any(lm[:, 0] < 0) or np.any(lm[:, 1] < 0) or np.any(lm[:, 0] >= w) or np.any(lm[:, 1] >= h):
        return False
    eye_d = float(np.linalg.norm(lm[0] - lm[1]))
    if eye_d < 4.0:
        return False
    eye_y = 0.5 * (lm[0, 1] + lm[1, 1])
    mouth_y = 0.5 * (lm[3, 1] + lm[4, 1])
    xl, xr = min(lm[0, 0], lm[1, 0]), max(lm[0, 0], lm[1, 0])
    nose_ok = xl - 0.25 * eye_d <= lm[2, 0] <= xr + 0.25 * eye_d
    vertical_ok = 0.45 * eye_d <= (mouth_y - eye_y) <= 2.2 * eye_d
    return bool(nose_ok and vertical_ok)


def detect_face_landmarks(rgb_u8: np.ndarray, min_score: float = 0.6) -> list[np.ndarray]:
    """Return a list of (5, 2) float32 landmark arrays [r_eye, l_eye, nose, r_mouth, l_mouth] in image px."""
    if not HAS_CV2:
        return []
    det = _get_yunet_detector()
    if det is None:
        return []
    h, w = rgb_u8.shape[:2]
    max_side = 960
    s = min(1.0, float(max_side) / float(max(h, w)))
    dw, dh = max(32, int(round(w * s))), max(32, int(round(h * s)))
    small = cv2.resize(rgb_u8, (dw, dh), interpolation=cv2.INTER_AREA) if s < 1.0 else rgb_u8
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    try:
        with _YUNET_LOCK:
            det.setInputSize((dw, dh))
            _, faces = det.detect(bgr)
    except Exception:
        return []
    if faces is None:
        return []
    out: list[np.ndarray] = []
    for row in faces:
        if float(row[-1]) < min_score:
            continue
        lm = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2) / s
        if _plausible_face(lm, w, h):
            out.append(lm)
    out.sort(key=lambda lm: -float(np.linalg.norm(lm[0] - lm[1])))
    # Duplicate suppression: YuNet can report the same face twice at different scales; restoring a face
    # twice compounds the "AI look". Drop a face whose eye-midpoint lies near an already kept face.
    kept: list[np.ndarray] = []
    for lm in out:
        c = 0.5 * (lm[0] + lm[1])
        d = float(np.linalg.norm(lm[0] - lm[1]))
        if all(float(np.linalg.norm(c - 0.5 * (k[0] + k[1]))) > 0.8 * max(d, float(np.linalg.norm(k[0] - k[1]))) for k in kept):
            kept.append(lm)
    return kept[:MAX_FACES]


def _restore_aligned(sess: object, size: int, face_rgb_u8: np.ndarray) -> np.ndarray:
    x = face_rgb_u8.astype(np.float32) * np.float32(1.0 / 127.5) - np.float32(1.0)
    x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])
    inp = sess.get_inputs()[0].name  # type: ignore[attr-defined]
    y = sess.run(None, {inp: x})[0][0]  # type: ignore[attr-defined]
    y = np.transpose(y, (1, 2, 0))
    y = (np.clip(y, -1.0, 1.0) + 1.0) * 127.5
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def _face_mask(size: int) -> np.ndarray:
    """Soft mask in aligned face space: full weight on the face, feathered towards the crop border."""
    m = np.zeros((size, size), dtype=np.float32)
    pad = int(round(size * 0.07))
    m[pad : size - pad, pad : size - pad] = 1.0
    k = max(3, int(round(size * 0.09)) | 1)
    return cv2.GaussianBlur(m, (k, k), sigmaX=size * 0.045)


def _occluder_keep_mask(aligned_u8: np.ndarray, restored_u8: np.ndarray) -> np.ndarray:
    """
    Where GFPGAN erased dark thin structures lying ON the face (hair strands in front of eyes/forehead,
    fingers, jewellery), keep the original pixels. Detected as: thin dark line in the input (black-hat)
    that the restored face made clearly brighter.
    """
    size = aligned_u8.shape[0]
    la = cv2.cvtColor(aligned_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lr = cv2.cvtColor(restored_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = max(7, int(round(size / 11)) | 1)  # thick blurry strands, not only fine lines
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    blackhat = cv2.morphologyEx(la, cv2.MORPH_BLACKHAT, se)
    erased = cv2.GaussianBlur(lr - la, (0, 0), 1.2)

    def _ss(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    keep = _ss(6.0, 20.0, erased) * _ss(5.0, 16.0, blackhat)
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    keep = cv2.GaussianBlur(keep, (0, 0), max(1.0, size / 256.0))
    return np.clip(keep * 1.3, 0.0, 1.0).astype(np.float32)


def restore_faces_inplace(rgb_u8: np.ndarray, strength: float) -> int:
    """
    Restore every sufficiently large face of `rgb_u8` (H, W, 3 uint8) in-place.
    `strength` in [0, 1] is the blend weight of the restored face. Returns the number of faces restored.
    """
    if strength <= 0.01 or not is_available():
        return 0
    landmarks = [lm for lm in detect_face_landmarks(rgb_u8) if float(np.linalg.norm(lm[0] - lm[1])) >= MIN_EYE_DIST_PX]
    if not landmarks:
        return 0

    restored_count = 0
    with _lock:
        entry = _get_session()
        if entry is None:
            return 0
        _, sess, size = entry
        template = FFHQ_TEMPLATE_512 * (float(size) / 512.0)
        mask_face = _face_mask(size)
        h, w = rgb_u8.shape[:2]
        for lm in landmarks:
            M, _ = cv2.estimateAffinePartial2D(lm, template, method=cv2.LMEDS)
            if M is None:
                continue
            aligned = cv2.warpAffine(rgb_u8, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            restored = _restore_aligned(sess, size, aligned)
            face_m = mask_face * (1.0 - _occluder_keep_mask(aligned, restored))

            inv = cv2.invertAffineTransform(M)
            # Only touch the bounding box the face maps to (keeps working RAM tiny on 25 MP outputs)
            corners = np.array([[0, 0, 1], [size, 0, 1], [0, size, 1], [size, size, 1]], dtype=np.float32) @ inv.T
            x0 = max(0, int(np.floor(corners[:, 0].min())) - 2)
            y0 = max(0, int(np.floor(corners[:, 1].min())) - 2)
            x1 = min(w, int(np.ceil(corners[:, 0].max())) + 2)
            y1 = min(h, int(np.ceil(corners[:, 1].max())) + 2)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            inv_local = inv.copy()
            inv_local[0, 2] -= x0
            inv_local[1, 2] -= y0
            bw, bh = x1 - x0, y1 - y0
            back = cv2.warpAffine(restored, inv_local, (bw, bh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            m = cv2.warpAffine(face_m, inv_local, (bw, bh), flags=cv2.INTER_LINEAR, borderValue=0.0)
            m = (np.clip(m, 0.0, 1.0) * np.float32(strength))[..., None]
            region = rgb_u8[y0:y1, x0:x1].astype(np.float32)
            # Faithfulness limit: GFPGAN may sharpen what is there, but not invent large new structures
            # (an eye where a hair strand covers it, a different lip shape). Large per-pixel changes are
            # soft-limited, which also tones down the over-made-up "AI face" look.
            delta = back.astype(np.float32) - region
            delta = MAX_FACE_CHANGE * np.tanh(delta / MAX_FACE_CHANGE)
            region += m * delta
            rgb_u8[y0:y1, x0:x1] = np.clip(np.rint(region), 0, 255).astype(np.uint8)
            restored_count += 1
    return restored_count


def strength_for(naturalness: float, mode: str) -> float:
    """Map the UI 'Doğallık' (naturalness) slider to a restore blend: 100% natural still keeps 40% restoration."""
    nat = float(np.clip(naturalness, 0.0, 1.0))
    s = 1.0 - 0.6 * nat
    if mode == "portrait":
        s = min(1.0, s + 0.10)
    return float(np.clip(s, 0.0, 1.0))
