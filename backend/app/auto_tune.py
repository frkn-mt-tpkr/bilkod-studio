"""
"Otomatik Ayar" mini-AI: analyses a photo on CPU in < 1 s and proposes enhance settings.

Signals (no extra model download needed):
- faces: YuNet detector (already shipped) -> count + relative face size
- blur: variance of the Laplacian + edge-width proxy on a 768 px luminance copy
- noise: robust MAD of the finest Laplacian band in flat areas
- jpeg: 8x8 block-boundary discontinuity ratio
- exposure / vividness: mean luminance, dark share, mean chroma

It also LEARNS from usage: whenever the user enhances a photo, the final slider values are stored together
with the photo's feature vector (`backend/data/auto_tune_history.json`, local only). New suggestions are
shifted towards what the user chose for the most similar past photos (k-nearest neighbours).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .image_io import decode_image
from .vision_ops import resize_rgb_u8

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "auto_tune_history.json"
MAX_HISTORY = 400
_hist_lock = threading.Lock()

FEATURE_KEYS = ("blur", "noise", "jpeg", "face_frac", "luma", "chroma")
SETTING_KEYS = ("naturalness", "sharpen", "denoise")


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def analyze_rgb(rgb_u8: np.ndarray) -> dict:
    h, w = rgb_u8.shape[:2]
    s = min(1.0, 768.0 / float(max(h, w)))
    small = resize_rgb_u8(rgb_u8, max(16, int(w * s)), max(16, int(h * s)), method="area") if s < 1.0 else rgb_u8
    Y = _luma(small)

    if cv2 is not None:
        lap = cv2.Laplacian(Y, cv2.CV_32F, ksize=3)
    else:  # pragma: no cover
        lap = (
            -4 * Y[1:-1, 1:-1] + Y[:-2, 1:-1] + Y[2:, 1:-1] + Y[1:-1, :-2] + Y[1:-1, 2:]
        )
    # Blur: Crete et al. no-reference perceptual blur metric. Re-blurring an already blurry photo changes
    # its neighbour differences very little, a sharp photo loses a lot. 0 = sharp .. 1 = very blurry.
    def _crete(axis: int) -> float:
        d = np.abs(np.diff(Y, axis=axis))
        k = np.ones(9, dtype=np.float32) / 9.0
        yb = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), axis, Y)
        db = np.abs(np.diff(yb, axis=axis))
        v = np.maximum(0.0, d - db)
        sd = float(d[2:-2, 2:-2].sum()) + 1e-6
        return (sd - float(v[2:-2, 2:-2].sum())) / sd

    crete = max(_crete(0), _crete(1))
    # Typical: crisp photo ~0.30-0.40, soft ~0.50, very blurry >= 0.65
    blur = float(np.clip((crete - 0.33) / 0.35, 0.0, 1.0))

    # Noise: MAD of Laplacian in flat areas (lowest-gradient 40%)
    gy, gx = np.gradient(Y)
    grad = np.hypot(gx, gy)
    flat = grad <= np.percentile(grad, 40)
    noise_sigma = float(1.4826 * np.median(np.abs(lap[flat]))) if np.any(flat) else 0.0
    noise = float(np.clip((noise_sigma - 1.0) / 7.0, 0.0, 1.0))

    # JPEG blockiness: discontinuity at 8-px boundaries vs elsewhere
    dx = np.abs(np.diff(Y, axis=1))
    if dx.shape[1] > 16:
        cols = np.arange(dx.shape[1])
        on = dx[:, (cols % 8) == 7].mean()
        off = dx[:, (cols % 8) != 7].mean() + 1e-3
        jpeg = float(np.clip((on / off - 1.0) / 0.6, 0.0, 1.0)) if s >= 0.999 else 0.0
    else:
        jpeg = 0.0

    # Plausibility-filtered landmarks (rejects hands/phones that the box detector sometimes reports)
    from .face_restore import detect_face_landmarks

    lms = detect_face_landmarks(rgb_u8)
    if lms:
        faces = lms
        face_area = sum(float(np.linalg.norm(lm[0] - lm[1])) ** 2 * 4.5 for lm in lms)
    else:
        faces = []
        face_area = 0.0
    face_frac = float(np.clip(face_area / float(h * w), 0.0, 1.0))

    luma = float(np.mean(Y) / 255.0)
    if cv2 is not None:
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        chroma = float(np.mean(np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)) / 60.0)
    else:  # pragma: no cover
        chroma = float(np.mean(np.std(small.astype(np.float32), axis=2)) / 60.0)
    chroma = float(np.clip(chroma, 0.0, 1.0))

    return {
        "width": int(w),
        "height": int(h),
        "megapixels": round(w * h / 1e6, 2),
        "faces": len(faces),
        "face_frac": round(face_frac, 4),
        "blur": round(blur, 3),
        "noise": round(noise, 3),
        "jpeg": round(jpeg, 3),
        "luma": round(luma, 3),
        "chroma": round(chroma, 3),
    }


def _heuristic_settings(f: dict) -> dict:
    blur, noise, jpeg, chroma = f["blur"], f["noise"], f["jpeg"], f["chroma"]
    has_face = f["faces"] > 0
    portrait = has_face and f["face_frac"] >= 0.06

    sharpen = 0.30 + 0.55 * blur - 0.20 * noise
    denoise = 0.10 + 0.60 * noise + 0.35 * jpeg
    naturalness = 0.45 + 0.15 * (1.0 if portrait else 0.0) + 0.20 * noise - 0.20 * blur
    mode = "portrait" if portrait else ("detail" if (not has_face and blur < 0.45) else "natural")
    return {
        "mode": mode,
        "naturalness": float(np.clip(naturalness, 0.20, 0.85)),
        "sharpen": float(np.clip(sharpen, 0.15, 0.90)),
        "denoise": float(np.clip(denoise, 0.05, 0.85)),
        "face_protect": bool(has_face),
        "scale": 4 if f["megapixels"] < 0.35 else 2,
        "vivid": chroma < 0.22,
    }


def _vec(f: dict) -> np.ndarray:
    return np.array([float(f.get(k, 0.0)) for k in FEATURE_KEYS], dtype=np.float32)


def _load_history() -> list[dict]:
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _learned_offset(f: dict, base: dict, k: int = 5) -> tuple[dict, int]:
    """Average (user choice - heuristic suggestion) of the k most similar past photos, distance-weighted."""
    hist = _load_history()
    if not hist:
        return {}, 0
    v = _vec(f)
    scored = []
    for e in hist:
        try:
            d = float(np.linalg.norm(_vec(e["features"]) - v))
            scored.append((d, e))
        except Exception:
            continue
    scored.sort(key=lambda t: t[0])
    near = [(d, e) for d, e in scored[:k] if d < 0.6]
    if not near:
        return {}, 0
    off = {}
    for key in SETTING_KEYS:
        wsum, acc = 0.0, 0.0
        for d, e in near:
            wgt = 1.0 / (0.05 + d)
            acc += wgt * (float(e["chosen"][key]) - float(e["suggested"][key]))
            wsum += wgt
        off[key] = acc / max(wsum, 1e-6)
    return off, len(near)


def suggest(raw_bytes: bytes) -> dict:
    decoded = decode_image(raw_bytes)
    feats = analyze_rgb(decoded.rgb)
    base = _heuristic_settings(feats)
    off, n = _learned_offset(feats, base)
    final = dict(base)
    for key, dv in off.items():
        final[key] = float(np.clip(base[key] + 0.8 * dv, 0.05, 0.95))
    notes = []
    notes.append(f"{feats['faces']} yüz bulundu" if feats["faces"] else "Yüz bulunmadı")
    notes.append("bulanık" if feats["blur"] > 0.55 else ("biraz yumuşak" if feats["blur"] > 0.25 else "net"))
    if feats["noise"] > 0.35:
        notes.append("gürültülü")
    if feats["jpeg"] > 0.4:
        notes.append("JPEG sıkıştırma izi var")
    if base["vivid"]:
        notes.append("renkler soluk")
    if n:
        notes.append(f"önceki {n} benzer fotoğraftaki tercihlerin uygulandı")
    return {"features": feats, "suggested": base, "settings": final, "learned_from": n, "summary": ", ".join(notes)}


def record_choice(features: dict, suggested: dict, chosen: dict) -> int:
    entry = {
        "t": time.time(),
        "features": {k: float(features.get(k, 0.0)) for k in FEATURE_KEYS},
        "suggested": {k: float(suggested.get(k, 0.5)) for k in SETTING_KEYS},
        "chosen": {k: float(chosen.get(k, 0.5)) for k in SETTING_KEYS},
    }
    with _hist_lock:
        hist = _load_history()
        hist.append(entry)
        hist = hist[-MAX_HISTORY:]
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = HISTORY_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(hist, ensure_ascii=False), encoding="utf-8")
        tmp.replace(HISTORY_PATH)
        return len(hist)


def quality_check(src_rgb: np.ndarray, out_rgb: np.ndarray) -> dict:
    """Post-enhance 'does it look artificial?' check on a 512 px copy."""
    def _prep(a: np.ndarray) -> np.ndarray:
        hh, ww = a.shape[:2]
        sc = 512.0 / float(max(hh, ww))
        return _luma(resize_rgb_u8(a, max(16, int(ww * sc)), max(16, int(hh * sc)), method="area"))

    ys, yo = _prep(src_rgb), _prep(out_rgb)
    if ys.shape != yo.shape:
        yo = _luma(resize_rgb_u8(np.stack([yo] * 3, -1).astype(np.uint8), ys.shape[1], ys.shape[0], method="area"))
    lap_s = np.abs(cv2.Laplacian(ys, cv2.CV_32F)) if cv2 is not None else np.abs(np.gradient(ys)[0])
    lap_o = np.abs(cv2.Laplacian(yo, cv2.CV_32F)) if cv2 is not None else np.abs(np.gradient(yo)[0])
    flat = lap_s <= np.percentile(lap_s, 50)
    texture_ratio = float((np.mean(lap_o[flat]) + 1e-3) / (np.mean(lap_s[flat]) + 1e-3))
    edge = lap_s >= np.percentile(lap_s, 95)
    edge_ratio = float((np.mean(lap_o[edge]) + 1e-3) / (np.mean(lap_s[edge]) + 1e-3))
    plastic = texture_ratio < 0.55
    oversharp = edge_ratio > 2.4
    note = ""
    if plastic:
        note = "Sonuç biraz plastik görünebilir: Doğallık'ı artırıp Gürültü Temizleme'yi azaltmayı deneyin."
    elif oversharp:
        note = "Kenarlar aşırı keskin olabilir: Netlik'i biraz azaltmayı deneyin."
    return {
        "texture_ratio": round(texture_ratio, 3),
        "edge_ratio": round(edge_ratio, 3),
        "artificial": bool(plastic or oversharp),
        "note": note,
    }
