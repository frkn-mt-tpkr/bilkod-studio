"""
Otomatik ayar: measures the photo (< 1 s on the CPU) and proposes Ölçek, Netlik gücü and Yüz belirginleştirme
for THAT photo. Nothing is learned or stored; the same photo always gets the same proposal.

Measurements:
- blur: Crete et al. no-reference blur metric on the luminance (0 = crisp .. 1 = very blurry)
- noise: robust MAD of the finest band in flat areas;  jpeg: 8x8 block-boundary discontinuity
- resolution: long side in pixels
- faces: YuNet face detector (neural network, already shipped) -> eye distance in pixels and the blur of
  the face area itself (a sharp background can hide a soft face, and vice versa)

How the proposal is made (kept deliberately simple so it is predictable):
- Netlik: 65 for a crisp photo up to 100 for a very blurry one; +10 for small photos (< 700 px), which need the
  AI detail most; never below 70 for noisy / JPEG-blocky photos, because a low value mixes the noise the AI
  removed back in.
- Yüz: 0 without a face (also skips the slow face step). Otherwise 45 for a large, sharp face up to 90 for a
  small or blurry one. Capped at 90 to stay natural.
- Ölçek: 4x below 700 px, 2x up to 2200 px, above that 1x (AI cleaning without enlarging further).
"""

from __future__ import annotations

import numpy as np

from .image_io import decode_image
from .vision_ops import resize_rgb_u8

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

ANALYSIS_SIDE = 1024
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def _crete_blur(Y: np.ndarray) -> float:
    """0 = crisp .. 1 = very blurry. Re-blurring a blurry image changes its neighbour differences little."""
    if min(Y.shape) < 12:
        return 0.5
    vals = []
    for axis, ksize in ((0, (1, 9)), (1, (9, 1))):
        yb = cv2.blur(Y, ksize)
        d = np.abs(np.diff(Y, axis=axis))[2:-2, 2:-2]
        db = np.abs(np.diff(yb, axis=axis))[2:-2, 2:-2]
        sd = float(d.sum()) + 1e-6
        vals.append((sd - float(np.maximum(0.0, d - db).sum())) / sd)
    # crisp photos ~0.30-0.40, soft ~0.50, very blurry >= 0.65
    return float(np.clip((max(vals) - 0.33) / 0.35, 0.0, 1.0))


def subject_blur(rgb_u8: np.ndarray, grid: int = 4) -> float:
    """Blur of the sharpest textured parts (20th percentile of a 4x4 grid): the subject, not the bokeh."""
    h, w = rgb_u8.shape[:2]
    s = min(1.0, ANALYSIS_SIDE / float(max(h, w)))
    small = resize_rgb_u8(rgb_u8, max(16, int(w * s)), max(16, int(h * s)), method="area") if s < 1.0 else rgb_u8
    Y = _luma(small)
    hh, ww = Y.shape
    vals = []
    for i in range(grid):
        for j in range(grid):
            b = Y[i * hh // grid : (i + 1) * hh // grid, j * ww // grid : (j + 1) * ww // grid]
            if b.size >= 144 and float(b.std()) > 6.0:
                vals.append(_crete_blur(b))
    return float(np.percentile(vals, 20)) if vals else 0.0


def analyze_rgb(rgb_u8: np.ndarray) -> dict:
    h, w = rgb_u8.shape[:2]
    s = min(1.0, ANALYSIS_SIDE / float(max(h, w)))
    small = resize_rgb_u8(rgb_u8, max(16, int(w * s)), max(16, int(h * s)), method="area") if s < 1.0 else rgb_u8
    Y = _luma(small)
    blur = _crete_blur(Y)

    # Immerkaer noise estimate, only in the flattest 10 % (smoothed gradient): hair or foliage is not noise
    resp = np.abs(cv2.filter2D(Y, -1, _IMMERKAER))[1:-1, 1:-1]
    gy, gx = np.gradient(cv2.GaussianBlur(Y, (0, 0), 1.0))
    grad = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.0)[1:-1, 1:-1]
    flat = grad <= np.percentile(grad, 10)
    noise_sigma = float(np.sqrt(np.pi / 2.0) / 6.0 * resp[flat].mean()) if np.any(flat) else 0.0
    noise = float(np.clip((noise_sigma - 1.0) / 4.0, 0.0, 1.0))  # luma sigma 1 -> 0, 5 -> 1

    jpeg = 0.0
    if s >= 0.999 and Y.shape[1] > 16:
        dx = np.abs(np.diff(Y, axis=1))
        cols = np.arange(dx.shape[1])
        on, off = dx[:, (cols % 8) == 7].mean(), dx[:, (cols % 8) != 7].mean() + 1e-3
        jpeg = float(np.clip((on / off - 1.0) / 0.6, 0.0, 1.0))

    from .face_restore import detect_face_landmarks

    eye_px, face_blur, faces = 0.0, 0.0, 0
    try:
        lms = detect_face_landmarks(rgb_u8)
    except Exception:
        lms = []
    if lms:
        faces = len(lms)
        lm = max(lms, key=lambda m: float(np.linalg.norm(m[0] - m[1])))
        eye_px = float(np.linalg.norm(lm[0] - lm[1]))
        cx, cy = float(lm[:, 0].mean()), float(lm[:, 1].mean())
        r = max(8, int(eye_px * 1.3))
        x0, x1 = max(0, int(cx - r)), min(w, int(cx + r))
        y0, y1 = max(0, int(cy - r)), min(h, int(cy + r))
        crop = _luma(rgb_u8[y0:y1, x0:x1])
        if crop.shape[0] >= 12 and crop.shape[1] >= 12:
            if max(crop.shape) > 256:
                f = 256.0 / max(crop.shape)
                crop = cv2.resize(crop, (max(12, int(crop.shape[1] * f)), max(12, int(crop.shape[0] * f))), interpolation=cv2.INTER_AREA)
            face_blur = _crete_blur(crop)

    return {
        "width": int(w),
        "height": int(h),
        "long_side": int(max(w, h)),
        "blur": round(blur, 3),
        "noise": round(noise, 3),
        "jpeg": round(jpeg, 3),
        "faces": faces,
        "eye_px": round(eye_px, 1),
        "face_blur": round(face_blur, 3),
    }


def _round5(v: float) -> int:
    return int(5 * round(v / 5.0))


def propose(a: dict) -> tuple[dict, str]:
    long_side = a["long_side"]
    small = long_side < 700
    scale = 4 if small else 2 if long_side <= 2200 else 1

    sharpen = 65.0 + 35.0 * a["blur"] + (10.0 if small else 0.0)
    dirty = max(a["noise"], a["jpeg"])
    sharpen = max(sharpen, 70.0 + 15.0 * dirty)
    sharpen = _round5(float(np.clip(sharpen, 40.0, 100.0)))

    if a["faces"] == 0:
        face = 0
    else:
        small_face = float(np.clip((90.0 - a["eye_px"]) / 70.0, 0.0, 1.0))  # 20 px eyes -> 1, 90+ px -> 0
        need = max(small_face, a["face_blur"])
        face = _round5(float(np.clip(45.0 + 45.0 * need, 45.0, 90.0)))

    parts = []
    parts.append("bulanık" if a["blur"] >= 0.6 else "biraz yumuşak" if a["blur"] >= 0.3 else "net")
    if a["noise"] >= 0.4:
        parts.append("gürültülü")
    if a["jpeg"] >= 0.5:
        parts.append("sıkıştırma izi var")
    parts.append(f"{long_side} px")
    if a["faces"]:
        parts.append("yüz küçük" if a["eye_px"] < 50 else "yüz bulanık" if a["face_blur"] >= 0.5 else "yüz net")
    else:
        parts.append("yüz yok")
    return {"scale": scale, "sharpen": sharpen, "face": face}, "Fotoğraf: " + ", ".join(parts) + "."


def suggest(raw_bytes: bytes) -> dict:
    from .enhancer import estimate_seconds

    decoded = decode_image(raw_bytes)
    analysis = analyze_rgb(decoded.rgb)
    settings, reason = propose(analysis)
    note = ""
    if analysis["blur"] < 0.3 and analysis["long_side"] >= 1280:
        note = (
            "Bu fotoğraf zaten net ve büyük. Büyütmenin farkı telefonda tam ekranda pek görünmez, "
            "ancak yakınlaştırınca, büyük ekranda ya da baskıda fark edilir."
        )
    estimates = {
        str(k): estimate_seconds(decoded.rgb, k, int(analysis["faces"]), float(analysis["eye_px"])) for k in (1, 2, 4)
    }
    from .sr_engine import upscaler

    return {
        "settings": settings,
        "analysis": analysis,
        "reason": reason,
        "note": note,
        "estimates": estimates,
        "speed_known": upscaler.speed_known(),
    }
