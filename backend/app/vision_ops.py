"""Core edge-preserving filtering, color space transforms, and face detection primitives.

Uses OpenCV (`cv2`) natively when installed, with exact vectorized NumPy/Pillow fallbacks
so every algorithm works deterministically offline in all environments.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_CV2 = False


# Cached OpenCV face detectors (YuNet ONNX for OpenCV 5.x + Haar Cascade fallback for OpenCV 4.x)
_FRONTAL_CASCADE = None
_ALT2_CASCADE = None
_CASCADES_INITIALIZED = False

_YUNET_DETECTOR = None
_YUNET_INITIALIZED = False
_YUNET_LOCK = threading.Lock()
_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _get_yunet_detector():
    """Initialize OpenCV `FaceDetectorYN` (YuNet) if supported and weights exist in `backend/models/`."""
    global _YUNET_DETECTOR, _YUNET_INITIALIZED
    if not HAS_CV2 or not hasattr(cv2, "FaceDetectorYN"):
        return None
    if not _YUNET_INITIALIZED:
        with _YUNET_LOCK:
            if not _YUNET_INITIALIZED:
                candidates = sorted(_MODELS_DIR.glob("*yunet*.onnx")) if _MODELS_DIR.exists() else []
                if candidates:
                    try:
                        _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
                            str(candidates[0]),
                            "",
                            (320, 320),
                            0.65,
                            0.3,
                            5000,
                        )
                    except Exception:
                        _YUNET_DETECTOR = None
                _YUNET_INITIALIZED = True
    return _YUNET_DETECTOR


def _get_haar_cascades() -> list:
    """Safely load legacy Haar cascades when running on OpenCV 4.x (`CascadeClassifier` removed in OpenCV 5.x)."""
    global _FRONTAL_CASCADE, _ALT2_CASCADE, _CASCADES_INITIALIZED
    if not HAS_CV2 or not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return []
    if not _CASCADES_INITIALIZED:
        try:
            haar_dir = getattr(cv2.data, "haarcascades", "")
            c1 = cv2.CascadeClassifier(haar_dir + "haarcascade_frontalface_default.xml")
            c2 = cv2.CascadeClassifier(haar_dir + "haarcascade_frontalface_alt2.xml")
            _FRONTAL_CASCADE = c1 if not c1.empty() else None
            _ALT2_CASCADE = c2 if not c2.empty() else None
        except Exception:
            _FRONTAL_CASCADE = None
            _ALT2_CASCADE = None
        _CASCADES_INITIALIZED = True
    return [c for c in (_FRONTAL_CASCADE, _ALT2_CASCADE) if c is not None]


def resize_float_2d(arr: np.ndarray, width: int, height: int, bilinear: bool = True) -> np.ndarray:
    """Resize a 2D float32 array cleanly without uint8 quantization."""
    h, w = arr.shape[:2]
    if w == width and h == height:
        return arr.astype(np.float32, copy=False)
    if HAS_CV2:
        interp = cv2.INTER_LINEAR if bilinear else cv2.INTER_AREA
        return cv2.resize(arr.astype(np.float32, copy=False), (width, height), interpolation=interp)
    pil_f = Image.fromarray(arr.astype(np.float32, copy=False), mode="F")
    resample = Image.Resampling.BILINEAR if bilinear else Image.Resampling.BOX
    return np.asarray(pil_f.resize((width, height), resample=resample), dtype=np.float32)


def resize_rgb_u8(rgb: np.ndarray, width: int, height: int, method: str = "lanczos") -> np.ndarray:
    """High-precision RGB uint8 resampling (Lanczos4 / Area / Bilinear)."""
    h, w = rgb.shape[:2]
    if w == width and h == height:
        return rgb.copy()
    if HAS_CV2:
        if method == "area":
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            out_bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        if method == "lanczos":
            # Pillow's 3-lobe Lanczos with antialiasing window has exceptionally clean frequency response
            pil_img = Image.fromarray(rgb, mode="RGB")
            return np.array(pil_img.resize((width, height), resample=Image.Resampling.LANCZOS), dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        out_bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

    pil_img = Image.fromarray(rgb, mode="RGB")
    if method == "area":
        resample = Image.Resampling.BOX
    elif method == "bilinear":
        resample = Image.Resampling.BILINEAR
    else:
        resample = Image.Resampling.LANCZOS
    return np.array(pil_img.resize((width, height), resample=resample), dtype=np.uint8)


def box_filter_2d(src: np.ndarray, radius: int) -> np.ndarray:
    """O(N) 2D box filter on float32 image with reflect border padding."""
    if radius <= 0:
        return src.astype(np.float32, copy=True)
    src_f = src.astype(np.float32, copy=False)
    if HAS_CV2:
        k = 2 * radius + 1
        return cv2.boxFilter(src_f, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REFLECT_101)

    h, w = src_f.shape[:2]
    r_y = min(radius, max(0, h - 1))
    r_x = min(radius, max(0, w - 1))
    if r_y == 0 and r_x == 0:
        return src_f.copy()

    # Use float64 accumulator to avoid precision drift in cumulative sums
    pad_spec = ((r_y, r_y), (r_x, r_x)) if src_f.ndim == 2 else ((r_y, r_y), (r_x, r_x), (0, 0))
    padded = np.pad(src_f.astype(np.float64), pad_spec, mode="reflect")

    ky = 2 * r_y + 1
    kx = 2 * r_x + 1

    # Cumulative sum along Y
    zero_row = np.zeros((1,) + padded.shape[1:], dtype=np.float64)
    cs_y = np.concatenate([zero_row, np.cumsum(padded, axis=0)], axis=0)
    mean_y = (cs_y[ky : ky + h] - cs_y[:h]) / float(ky)

    # Cumulative sum along X
    zero_col_shape = (mean_y.shape[0], 1) + (() if src_f.ndim == 2 else (mean_y.shape[2],))
    zero_col = np.zeros(zero_col_shape, dtype=np.float64)
    cs_x = np.concatenate([zero_col, np.cumsum(mean_y, axis=1)], axis=1)
    out = (cs_x[:, kx : kx + w] - cs_x[:, :w]) / float(kx)
    return out.astype(np.float32)


def gaussian_blur_2d(src: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth float32 2D array with Gaussian kernel (reflect borders, zero quantization)."""
    if sigma <= 0.15:
        return src.astype(np.float32, copy=True)
    src_f = src.astype(np.float32, copy=False)
    if HAS_CV2:
        k = int(round(sigma * 6.0)) | 1
        k = max(3, k)
        return cv2.GaussianBlur(src_f, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)

    h, w = src_f.shape[:2]
    # For wide spatial feathers (e.g. face/skin masks), multi-scale downsample + separable Gaussian is ultra-fast
    if sigma > 6.0 and min(h, w) > 64:
        factor = min(4, max(2, int(sigma // 3.0)))
        small_w = max(8, w // factor)
        small_h = max(8, h // factor)
        small = resize_float_2d(src_f, small_w, small_h, bilinear=False)
        blurred_small = gaussian_blur_2d(small, sigma / float(factor))
        return resize_float_2d(blurred_small, w, h, bilinear=True)

    radius = max(1, min(int(np.ceil(3.0 * sigma)), max(1, min(h, w) - 1)))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (xs / float(sigma)) ** 2)
    kernel /= np.sum(kernel)

    # Separable 1D convolution along X then Y
    padded_x = np.pad(src_f, ((0, 0), (radius, radius)), mode="reflect")
    acc_x = np.zeros_like(src_f, dtype=np.float32)
    for i, weight in enumerate(kernel):
        acc_x += weight * padded_x[:, i : i + w]

    padded_y = np.pad(acc_x, ((radius, radius), (0, 0)), mode="reflect")
    acc_y = np.zeros_like(src_f, dtype=np.float32)
    for i, weight in enumerate(kernel):
        acc_y += weight * padded_y[i : i + h, :]
    return acc_y


def guided_filter_2d(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int,
    eps: float,
    subsample: int = 1,
) -> np.ndarray:
    """
    Fast Guided Filter (He, Sun & Tang) on 2D float32 arrays.
    Strictly preserves strong edges without gradient reversal, completely eliminating
    sharpening halos and cross-edge color bleeding.
    """
    if radius <= 0:
        return src.astype(np.float32, copy=True)

    I_full = guide.astype(np.float32, copy=False)
    p_full = src.astype(np.float32, copy=False)
    h, w = I_full.shape[:2]

    s = max(1, int(subsample))
    if s > 1 and min(h, w) >= 4 * s:
        sh, sw = max(4, h // s), max(4, w // s)
        I_sub = resize_float_2d(I_full, sw, sh, bilinear=False)
        p_sub = resize_float_2d(p_full, sw, sh, bilinear=False)
        r_sub = max(1, radius // s)
    else:
        I_sub = I_full
        p_sub = p_full
        r_sub = radius
        s = 1

    mean_I = box_filter_2d(I_sub, r_sub)
    mean_p = box_filter_2d(p_sub, r_sub)
    mean_Ip = box_filter_2d(I_sub * p_sub, r_sub)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = box_filter_2d(I_sub * I_sub, r_sub)
    var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)

    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I

    mean_a = box_filter_2d(a, r_sub)
    mean_b = box_filter_2d(b, r_sub)

    if s > 1:
        mean_a = resize_float_2d(mean_a, w, h, bilinear=True)
        mean_b = resize_float_2d(mean_b, w, h, bilinear=True)

    return mean_a * I_full + mean_b


def local_min_max_2d(arr: np.ndarray, radius: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Compute local neighborhood min and max on 2D float32 array for overshoot/halo clamping."""
    src = arr.astype(np.float32, copy=False)
    if radius <= 0:
        return src.copy(), src.copy()
    if HAS_CV2:
        k = 2 * radius + 1
        kernel = np.ones((k, k), dtype=np.uint8)
        lmin = cv2.erode(src, kernel, borderType=cv2.BORDER_REFLECT_101)
        lmax = cv2.dilate(src, kernel, borderType=cv2.BORDER_REFLECT_101)
        return lmin, lmax

    h, w = src.shape[:2]
    r = min(radius, max(1, min(h, w) - 1))
    pad_x = np.pad(src, ((0, 0), (r, r)), mode="reflect")
    min_x = pad_x[:, r : r + w].copy()
    max_x = pad_x[:, r : r + w].copy()
    for d in range(-r, r + 1):
        if d == 0:
            continue
        sl = pad_x[:, r + d : r + d + w]
        np.minimum(min_x, sl, out=min_x)
        np.maximum(max_x, sl, out=max_x)

    pad_y_min = np.pad(min_x, ((r, r), (0, 0)), mode="reflect")
    pad_y_max = np.pad(max_x, ((r, r), (0, 0)), mode="reflect")
    lmin = pad_y_min[r : r + h, :].copy()
    lmax = pad_y_max[r : r + h, :].copy()
    for d in range(-r, r + 1):
        if d == 0:
            continue
        np.minimum(lmin, pad_y_min[r + d : r + d + h, :], out=lmin)
        np.maximum(lmax, pad_y_max[r + d : r + d + h, :], out=lmax)
    return lmin, lmax


def sobel_gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Compute Sobel edge magnitude on 2D float32 image."""
    g = gray.astype(np.float32, copy=False)
    if HAS_CV2:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        return np.hypot(gx, gy)

    p = np.pad(g, ((1, 1), (1, 1)), mode="reflect")
    gx = (
        -1.0 * p[:-2, :-2]
        + 1.0 * p[:-2, 2:]
        - 2.0 * p[1:-1, :-2]
        + 2.0 * p[1:-1, 2:]
        - 1.0 * p[2:, :-2]
        + 1.0 * p[2:, 2:]
    )
    gy = (
        -1.0 * p[:-2, :-2]
        - 2.0 * p[:-2, 1:-1]
        - 1.0 * p[:-2, 2:]
        + 1.0 * p[2:, :-2]
        + 2.0 * p[2:, 1:-1]
        + 1.0 * p[2:, 2:]
    )
    return np.hypot(gx, gy)


def rgb_to_lab_f32(rgb_u8_or_f32: np.ndarray) -> np.ndarray:
    """
    Convert sRGB (uint8 [0..255] or float32 [0..1]) to true CIE Lab float32:
      L in [0..100], a in [-128..127], b in [-128..127].
    """
    if rgb_u8_or_f32.dtype == np.uint8:
        rgb01 = rgb_u8_or_f32.astype(np.float32) / 255.0
    else:
        rgb01 = np.clip(rgb_u8_or_f32.astype(np.float32, copy=False), 0.0, 1.0)

    if HAS_CV2:
        return cv2.cvtColor(rgb01, cv2.COLOR_RGB2Lab)

    # Exact sRGB -> Linear RGB (IEC 61966-2-1)
    lin = np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4).astype(np.float32)

    # Linear sRGB -> CIE XYZ (D65) with white point normalization
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    delta3 = (6.0 / 29.0) ** 3  # 0.00885645
    kappa = (1.0 / 3.0) * ((29.0 / 6.0) ** 2)  # 7.787037

    fx = np.where(x > delta3, np.cbrt(np.maximum(x, 0.0)), kappa * x + 4.0 / 29.0)
    fy = np.where(y > delta3, np.cbrt(np.maximum(y, 0.0)), kappa * y + 4.0 / 29.0)
    fz = np.where(z > delta3, np.cbrt(np.maximum(z, 0.0)), kappa * z + 4.0 / 29.0)

    L = 116.0 * fy - 16.0
    a_ch = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a_ch, b_ch], axis=-1).astype(np.float32)


def lab_f32_to_rgb_u8(lab: np.ndarray) -> np.ndarray:
    """Convert true CIE Lab float32 (L in [0..100], a/b in [-128..127]) back to sRGB uint8."""
    lab_f = lab.astype(np.float32, copy=False)
    if HAS_CV2:
        rgb01 = cv2.cvtColor(lab_f, cv2.COLOR_Lab2RGB)
        return np.clip(np.rint(rgb01 * 255.0), 0, 255).astype(np.uint8)

    L = np.clip(lab_f[..., 0], 0.0, 100.0)
    a_ch = lab_f[..., 1]
    b_ch = lab_f[..., 2]

    fy = (L + 16.0) / 116.0
    fx = fy + a_ch / 500.0
    fz = fy - b_ch / 200.0

    delta = 6.0 / 29.0
    inv_kappa = 3.0 * (delta**2)

    x = 0.95047 * np.where(fx > delta, fx**3, inv_kappa * (fx - 4.0 / 29.0))
    y = 1.00000 * np.where(fy > delta, fy**3, inv_kappa * (fy - 4.0 / 29.0))
    z = 1.08883 * np.where(fz > delta, fz**3, inv_kappa * (fz - 4.0 / 29.0))

    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    lin = np.clip(np.stack([r_lin, g_lin, b_lin], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def rgb_to_ycrcb_f32(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert RGB uint8 to ITU-R BT.601 full-range (Y, Cr, Cb) float32 matching OpenCV conventions."""
    if HAS_CV2:
        ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
        return ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]

    r = rgb_u8[..., 0].astype(np.float32)
    g = rgb_u8[..., 1].astype(np.float32)
    b = rgb_u8[..., 2].astype(np.float32)
    Y = 0.299 * r + 0.587 * g + 0.114 * b
    Cr = (r - Y) * 0.713 + 128.0
    Cb = (b - Y) * 0.564 + 128.0
    return Y, Cr, Cb


def ycrcb_f32_to_rgb_u8(Y: np.ndarray, Cr: np.ndarray, Cb: np.ndarray) -> np.ndarray:
    """Convert ITU-R BT.601 full-range (Y, Cr, Cb) float32 [0..255] back to sRGB uint8."""
    y_c = np.clip(Y, 0.0, 255.0)
    cr_d = Cr - 128.0
    cb_d = Cb - 128.0
    r = y_c + 1.402525 * cr_d
    g = y_c - 0.344340 * cb_d - 0.714401 * cr_d
    b = y_c + 1.773050 * cb_d
    return np.clip(np.rint(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def compute_skin_likelihood(rgb_u8: np.ndarray) -> np.ndarray:
    """
    Smooth continuous human skin-tone probability map in [0.0, 1.0] using YCrCb chromaticity
    ellipsoid (zero hard binary steps).
    """
    Y, Cr, Cb = rgb_to_ycrcb_f32(rgb_u8)
    # Center of human skin gamut across diverse skin tones in BT.601 YCrCb
    d_cr = (Cr - 151.0) / 21.0
    d_cb = (Cb - 106.0) / 20.0
    chroma_prob = np.exp(-0.5 * (d_cr * d_cr + d_cb * d_cb))
    # Suppress deep shadows and blown specular highlights
    luma_gate = np.clip((Y - 28.0) / 32.0, 0.0, 1.0) * np.clip((252.0 - Y) / 14.0, 0.25, 1.0)
    return (chroma_prob * luma_gate).astype(np.float32)


def _nms_boxes(boxes: list[tuple[int, int, int, int]], iou_thresh: float = 0.35) -> list[tuple[int, int, int, int]]:
    if len(boxes) <= 1:
        return boxes
    # Sort largest area first
    sorted_b = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for bx, by, bw, bh in sorted_b:
        overlap = False
        for kx, ky, kw, kh in kept:
            ix1 = max(bx, kx)
            iy1 = max(by, ky)
            ix2 = min(bx + bw, kx + kw)
            iy2 = min(by + bh, ky + kh)
            if ix2 > ix1 and iy2 > iy1:
                inter = float((ix2 - ix1) * (iy2 - iy1))
                union = float(bw * bh + kw * kh) - inter
                if union > 0 and (inter / union) > iou_thresh:
                    overlap = True
                    break
                # Also suppress nested box inside larger face box
                if inter / float(min(bw * bh, kw * kh)) > 0.65:
                    overlap = True
                    break
        if not overlap:
            kept.append((bx, by, bw, bh))
    return kept


def _detect_faces_viola_skin_fallback(rgb_u8: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    High-precision skin-blob + Viola-Jones eye-bridge-cheek structural face detector.
    Requires BOTH skin-chromaticity head geometry AND symmetric dark-eye / bright-bridge / bright-cheek
    features, preventing false positives on non-face objects or landscapes.
    """
    orig_h, orig_w = rgb_u8.shape[:2]
    if min(orig_h, orig_w) < 24:
        return []

    max_dim = 240
    scale = min(1.0, float(max_dim) / float(max(orig_h, orig_w)))
    sw = max(24, int(round(orig_w * scale)))
    sh = max(24, int(round(orig_h * scale)))
    small = resize_rgb_u8(rgb_u8, sw, sh, method="area") if scale < 1.0 else rgb_u8

    skin_prob = compute_skin_likelihood(small)
    Y, _, _ = rgb_to_ycrcb_f32(small)
    grad = sobel_gradient_magnitude(Y)

    # Smooth skin probability slightly to bridge dark eyes/eyebrows inside a face oval
    skin_smooth = box_filter_2d(skin_prob, radius=max(1, min(sw, sh) // 45))
    mask = skin_smooth > 0.44

    # Reject if nearly entire frame is uniform skin-like color (e.g. beige wall/sand)
    total_px = float(sw * sh)
    skin_ratio = float(np.count_nonzero(mask)) / total_px
    if skin_ratio < 0.012 or skin_ratio > 0.72:
        return []

    # Connected components on compact boolean grid (<= 240x240)
    visited = np.zeros((sh, sw), dtype=bool)
    boxes: list[tuple[int, int, int, int]] = []

    ys, xs = np.nonzero(mask)
    for idx in range(len(ys)):
        sy, sx = int(ys[idx]), int(xs[idx])
        if visited[sy, sx]:
            continue
        # Iterative BFS flood-fill
        stack = [(sy, sx)]
        visited[sy, sx] = True
        min_x = max_x = sx
        min_y = max_y = sy
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            if cx < min_x:
                min_x = cx
            elif cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            elif cy > max_y:
                max_y = cy
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < sh and 0 <= nx < sw and not visited[ny, nx] and mask[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))

        bw = max_x - min_x + 1
        bh = max_y - min_y + 1
        if bw < max(12, int(0.06 * sw)) or bh < max(14, int(0.06 * sh)):
            continue
        if area / total_px < 0.010 or area / total_px > 0.65:
            continue

        # If neck/shoulders extend height, focus on upper head region (bh <= 1.35 * bw)
        head_bh = min(bh, int(round(bw * 1.30)))
        aspect = float(bw) / float(max(1, head_bh))
        if not (0.55 <= aspect <= 1.42):
            continue

        head_mask = mask[min_y : min_y + head_bh, min_x : min_x + bw]
        fill_ratio = float(np.count_nonzero(head_mask)) / float(bw * head_bh)
        if not (0.42 <= fill_ratio <= 0.96):
            continue

        # Viola-Jones Haar Features #1 & #2 inside candidate skin box (min_y = forehead hairline)
        roi_y = Y[min_y : min_y + head_bh, min_x : min_x + bw]
        roi_g = grad[min_y : min_y + head_bh, min_x : min_x + bw]

        ey0, ey1 = int(0.14 * head_bh), max(int(0.14 * head_bh) + 2, int(0.45 * head_bh))
        cy0, cy1 = int(0.45 * head_bh), max(int(0.45 * head_bh) + 2, int(0.63 * head_bh))
        lx0, lx1 = int(0.14 * bw), max(int(0.14 * bw) + 2, int(0.43 * bw))
        mx0, mx1 = int(0.43 * bw), max(int(0.43 * bw) + 1, int(0.57 * bw))
        rx0, rx1 = int(0.57 * bw), max(int(0.57 * bw) + 2, int(0.86 * bw))

        left_eye_luma = float(np.mean(roi_y[ey0:ey1, lx0:lx1]))
        right_eye_luma = float(np.mean(roi_y[ey0:ey1, rx0:rx1]))
        bridge_luma = float(np.mean(roi_y[ey0:ey1, mx0:mx1]))
        # Measure outer cheeks (excluding central nose shadow)
        cheek_luma = 0.5 * (
            float(np.mean(roi_y[cy0:cy1, lx0:lx1])) + float(np.mean(roi_y[cy0:cy1, rx0:rx1]))
        )

        eye_edge = 0.5 * (
            float(np.mean(roi_g[ey0:ey1, lx0:lx1])) + float(np.mean(roi_g[ey0:ey1, rx0:rx1]))
        )
        cheek_edge = (
            0.5 * (float(np.mean(roi_g[cy0:cy1, lx0:lx1])) + float(np.mean(roi_g[cy0:cy1, rx0:rx1]))) + 1e-3
        )

        # Classic Viola-Jones criteria:
        # 1) Eye-bridge-eye dark/bright/dark horizontal contrast + higher edge energy in eyes than cheeks
        # 2) Eyes darker than cheeks below them
        eyes_darker_than_cheeks = (cheek_luma - left_eye_luma > 2.5) and (cheek_luma - right_eye_luma > 2.5)
        bridge_brighter_than_eyes = (bridge_luma - left_eye_luma > 4.0) and (bridge_luma - right_eye_luma > 4.0)
        eye_symmetry = abs(left_eye_luma - right_eye_luma) < 32.0
        eye_structure = eye_edge > 1.18 * cheek_edge

        if eye_symmetry and (
            (bridge_brighter_than_eyes and (eyes_darker_than_cheeks or eye_structure))
            or (eyes_darker_than_cheeks and eye_structure)
        ):
            inv = 1.0 / scale
            crown_pad = int(round(0.14 * head_bh * inv))
            fx = max(0, int(round(min_x * inv)))
            fy = max(0, int(round(min_y * inv)) - crown_pad)
            fw = min(orig_w - fx, int(round(bw * inv)))
            fh = min(orig_h - fy, int(round(head_bh * inv)) + crown_pad)
            if fw >= 16 and fh >= 16:
                boxes.append((fx, fy, fw, fh))

    return _nms_boxes(boxes)


def detect_faces(rgb_u8: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Detect faces in sRGB uint8 image, returning list of (x, y, w, h) bounding boxes.
    1. OpenCV 5.x `FaceDetectorYN` (YuNet ONNX) when available
    2. OpenCV 4.x `CascadeClassifier` (Haar) when available
    3. Viola-Jones skin-chromaticity + eye-bridge structural detector fallback
    """
    h, w = rgb_u8.shape[:2]
    if min(h, w) < 24:
        return []

    detected: list[tuple[int, int, int, int]] = []

    if HAS_CV2:
        # 1. Try modern OpenCV YuNet ONNX detector (OpenCV 4.6+ / 5.x)
        yunet = _get_yunet_detector()
        if yunet is not None:
            max_det_side = 640
            scale = min(1.0, float(max_det_side) / float(max(h, w)))
            dw = max(32, int(round(w * scale)))
            dh = max(32, int(round(h * scale)))
            det_rgb = resize_rgb_u8(rgb_u8, dw, dh, method="area") if scale < 1.0 else rgb_u8
            det_bgr = cv2.cvtColor(det_rgb, cv2.COLOR_RGB2BGR)
            try:
                with _YUNET_LOCK:
                    yunet.setInputSize((dw, dh))
                    _, faces_mat = yunet.detect(det_bgr)
                if faces_mat is not None and len(faces_mat) > 0:
                    inv = 1.0 / scale
                    for row in faces_mat:
                        rx, ry, rw, rh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        fx = max(0, int(round(rx * inv)))
                        fy = max(0, int(round(ry * inv)))
                        fw = min(w - fx, int(round(rw * inv)))
                        fh = min(h - fy, int(round(rh * inv)))
                        if fw >= 16 and fh >= 16:
                            detected.append((fx, fy, fw, fh))
            except Exception:
                pass

        # 2. Try legacy OpenCV Haar Cascades (OpenCV 4.x)
        if not detected:
            cascades = _get_haar_cascades()
            if cascades:
                max_det_side = 800
                scale = min(1.0, float(max_det_side) / float(max(h, w)))
                det_img = (
                    resize_rgb_u8(rgb_u8, int(round(w * scale)), int(round(h * scale)), method="area")
                    if scale < 1.0
                    else rgb_u8
                )
                gray = cv2.cvtColor(det_img, cv2.COLOR_RGB2GRAY)
                gray = cv2.equalizeHist(gray)
                min_face = max(24, int(round(min(det_img.shape[:2]) * 0.06)))

                for cascade in cascades:
                    rects = cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.12,
                        minNeighbors=5,
                        minSize=(min_face, min_face),
                    )
                    if rects is not None and len(rects) > 0:
                        inv = 1.0 / scale
                        for rx, ry, rw, rh in rects:
                            fx = max(0, int(round(rx * inv)))
                            fy = max(0, int(round(ry * inv)))
                            fw = min(w - fx, int(round(rw * inv)))
                            fh = min(h - fy, int(round(rh * inv)))
                            detected.append((fx, fy, fw, fh))
                    if detected:
                        break

    # 3. Structural Viola-Jones + YCrCb skin-oval fallback (also handles synthetic/stylized portraits)
    if not detected:
        detected = _detect_faces_viola_skin_fallback(rgb_u8)

    return _nms_boxes(detected)
