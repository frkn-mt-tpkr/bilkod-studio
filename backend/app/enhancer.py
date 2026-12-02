"""Modül 2 — Doğal Kalite Artırma ve Süper Çözünürlük Motoru (`enhancer.py`).

Temel İlkeler:
- Ağır PyTorch bağımlılığı yoktur; MX330 (2GB VRAM) ve CPU üzerinde hafif çalışır.
- ONNX modeli mevcutsa tile-tabanlı (raised-cosine feather overlap + reflect padding) ONNX Süper Çözünürlük kullanır;
  çevrimdışı veya model yoksa deterministik Çok Ölçekli Guided Pyramid + Iterative Back-Projection + Lanczos4
  hibrit motoru %100 yerel çalışır (`256x256` tile + `16px` feather overlap ile düşük bellek tüketimi).
- Doğal Görünüm Koruma:
  1. EXIF yönelimi (`exif_transpose`), ICC -> sRGB dönüşümü ve RGBA alfa ayrımı korunur.
  2. Gürültü azaltma CIE Lab uzayında yapılır: Chroma (a/b) güçlü temizlenir, Luminance (L) doğal gren/dokuyu silmez.
  3. Keskinleştirme yalnızca L kanalında, kenar korumalı Guided Filter taban-detay ayrımı ve yerel min/max
     overshoot-clamping ile yapılır; beyaz/siyah halo (kontur parlaması) oluşmaz.
  4. Yüz & Cilt Koruma (`face_protect=True`): OpenCV Haar Cascade + YCrCb sürekli cilt olasılık maskesi (Gaussian
     feather geçişli) ile ciltte plastikleşme/gözenek patlaması önlenir; göz, kaş ve saç kenarları korunur.
  5. `naturalness` (0.0 - 1.0, varsayılan 0.75): Lanczos4 doğal tabanı ve organik mikro-doku ile frekans-duyarlı
     harmanlama yaparak yapay "AI filtreli" görünümü engeller.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

from .image_io import decode_image, encode_image
from .jobs import EnhanceCancelledError, JobProgress, SubProgress, job_registry
from . import face_restore
from .model_manager import (
    _balanced_tile_ranges,
    _extract_reflect_patch,
    _raised_cosine_ramp_1d,
    onnx_manager,
)
from .vision_ops import (
    HAS_CV2,
    box_filter_2d,
    compute_skin_likelihood,
    cv2,
    detect_faces,
    gaussian_blur_2d,
    guided_filter_2d,
    lab_f32_to_rgb_u8,
    local_min_max_2d,
    resize_float_2d,
    resize_rgb_u8,
    rgb_to_lab_f32,
    sobel_gradient_magnitude,
)

# Safety cap for 2GB VRAM / low Windows commit-limit protection:
# Preserves full 1440x1080 -> 4x (5760x4320 = 24.88 MP) while preventing 36 MP+ commit spikes.
MAX_OUTPUT_SIDE = 6144
MAX_OUTPUT_PIXELS = 25_000_000

VALID_SCALES = (1, 2, 4)
VALID_MODES = ("natural", "detail", "portrait")

# Serialize heavy image enhancements so back-to-back uploads never double peak RAM on low-commit laptops.
_ENHANCE_LOCK = threading.Lock()

# Extra mid-band clarity for structured dark texture (hair). 0 disables.
DARK_TEXTURE_BOOST = float(os.environ.get("LOKAL_DARK_TEXTURE_BOOST", "2.4"))
# Muted-colour lift (vibrance) strength.
VIBRANCE = float(os.environ.get("LOKAL_VIBRANCE", "0.18"))


@dataclass
class EnhanceResult:
    """Encoded output image and diagnostic telemetry headers."""

    image_bytes: bytes
    media_type: str
    output_width: int
    output_height: int
    engine_used: str
    faces_protected: int
    process_ms: int
    # Visible note for the user when an optional step could not run (never a silent skip)
    warning: str = ""


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """C1-continuous Hermite ramp in [0, 1] (no visible kinks / Mach bands in tone-dependent gates)."""
    t = np.clip((x - edge0) / max(1e-6, (edge1 - edge0)), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _shadow_weight(L: np.ndarray) -> np.ndarray:
    """~1.0 in deep shadows (CIE L <= 6), smoothly falling to 0.0 above L ~ 34 (where sensor noise dominates texture)."""
    return (1.0 - _smoothstep(6.0, 34.0, L)).astype(np.float32)


def _robust_flat_noise_sigma(detail: np.ndarray, L: np.ndarray) -> float:
    """
    Robust luminance noise estimate (CIE L units) measured ONLY on the flattest 25% of the image
    (lowest local gradient), using the MAD estimator sigma = 1.4826 * median(|detail|).
    Real texture (foliage, fabric, hair) lives in high-gradient areas, so it is not mistaken for noise.
    """
    if detail.size < 64:
        return 0.35
    grad = sobel_gradient_magnitude(gaussian_blur_2d(L, sigma=1.0))
    thresh = float(np.percentile(grad, 25.0))
    flat = np.abs(detail[grad <= thresh])
    if flat.size < 32:
        flat = np.abs(detail).ravel()
    sigma = 1.4826 * float(np.median(flat))
    return float(np.clip(sigma, 0.05, 3.0))


def _estimate_global_luma_noise_sigma(rgb_u8: np.ndarray, r_fine: int, max_side: int = 768) -> float:
    """Global noise estimate from a central crop so every output tile cores with the SAME threshold (seam-free)."""
    h, w = rgb_u8.shape[:2]
    ch, cw = min(h, max_side), min(w, max_side)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    L = rgb_to_lab_f32(rgb_u8[y0 : y0 + ch, x0 : x0 + cw])[..., 0]
    guide = np.clip(L / 100.0, 0.0, 1.0)
    detail = L - guided_filter_2d(guide, L, radius=r_fine, eps=0.0016, subsample=1)
    return _robust_flat_noise_sigma(detail, L)


def _hash_grain_2d(y0: int, x0: int, h: int, w: int, seed: int = 0x2545F491) -> np.ndarray:
    """
    Deterministic, position-addressed (absolute pixel coordinate) zero-mean grain field with ~unit variance.
    Because each value depends only on (y, x), overlapping tiles generate IDENTICAL grain -> no seams and
    no variance dip in feathered overlaps. Triangular PDF (sum of 2 uniforms) mimics photographic grain.
    """
    yy = np.arange(y0, y0 + h, dtype=np.uint32)[:, None]
    xx = np.arange(x0, x0 + w, dtype=np.uint32)[None, :]
    with np.errstate(over="ignore"):
        v = (xx * np.uint32(0x9E3779B1)) ^ (yy * np.uint32(0x85EBCA77)) ^ np.uint32(seed)
        v ^= v >> np.uint32(16)
        v *= np.uint32(0x7FEB352D)
        v ^= v >> np.uint32(15)
        v *= np.uint32(0x846CA68B)
        v ^= v >> np.uint32(16)
        u1 = (v & np.uint32(0xFFFF)).astype(np.float32) / 65535.0
        u2 = (v >> np.uint32(16)).astype(np.float32) / 65535.0
    # Triangular PDF on [-1, 1] has variance 1/6 -> normalize to unit variance
    tri = (u1 + u2 - 1.0) * np.float32(np.sqrt(6.0))
    # Very slight spatial correlation: organic film-like grain instead of harsh single-pixel digital noise
    return gaussian_blur_2d(tri.astype(np.float32), sigma=0.55) * np.float32(1.55)


def _make_feather_window_2d(h: int, w: int, overlap: int) -> np.ndarray:
    """Create C1-smooth raised-cosine 2D feather mask of shape (H, W, 1)."""
    if overlap <= 0 or min(h, w) <= 2 * overlap:
        return np.ones((h, w, 1), dtype=np.float32)

    t = (np.arange(overlap, dtype=np.float32) + 0.5) / float(overlap)
    ramp = np.maximum(0.5 * (1.0 - np.cos(np.pi * t)), 1e-3)

    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    wy[:overlap] = ramp
    wy[-overlap:] = ramp[::-1]
    wx[:overlap] = ramp
    wx[-overlap:] = ramp[::-1]
    return (wy[:, None] * wx[None, :])[..., None].astype(np.float32)


def build_face_skin_protection_mask(
    rgb_u8: np.ndarray,
    faces: list[tuple[int, int, int, int]],
    mode: str = "natural",
) -> Optional[np.ndarray]:
    """
    Build a smooth, feathered [0.0, 1.0] protection mask for faces & skin tones.
    - Combines detected face ellipses (including forehead & neck cushion) with continuous YCrCb skin probability.
    - Avoids false-positive warm sunset/architecture suppression when `faces` is empty (only applies a light
      skin-tone fallback if `mode == 'portrait'`).
    - Reduces mask weight along strong structural edges (eyes, eyelashes, eyebrows, hair) so they stay crisp.
    - Applies Gaussian feathering so mask boundaries never produce visible seams.
    """
    if not faces and mode != "portrait":
        return None

    h, w = rgb_u8.shape[:2]
    skin_prob = compute_skin_likelihood(rgb_u8)

    if faces:
        yy, xx = np.ogrid[:h, :w]
        face_field = np.zeros((h, w), dtype=np.float32)
        wide_field = np.zeros((h, w), dtype=np.float32)

        for fx, fy, fw, fh in faces:
            cx = fx + 0.50 * fw
            cy = fy + 0.54 * fh
            rx = max(4.0, 0.58 * fw)
            ry = max(4.0, 0.76 * fh)

            dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            core_ellipse = np.exp(-0.5 * (dist2**1.5)).astype(np.float32)

            dist2_wide = ((xx - cx) / (rx * 1.45)) ** 2 + ((yy - (fy + 0.65 * fh)) / (ry * 1.55)) ** 2
            wide_ellipse = np.exp(-0.5 * dist2_wide).astype(np.float32)

            np.maximum(face_field, core_ellipse, out=face_field)
            np.maximum(wide_field, wide_ellipse, out=wide_field)

        # Skin-tone probability counts ONLY near detected faces (forehead/neck/ears cushion). The old global
        # `max(wide_field, 0.55)` floor made every warm wall, wood, sand or sunset pixel in a general photo
        # "skin" (~90% coverage), which suppressed sharpening across the whole frame whenever one face existed.
        combined = np.maximum(0.72 * face_field, skin_prob * wide_field)
    else:
        # Gentle fallback strictly when user explicitly selected Portrait mode
        combined = 0.28 * skin_prob

    # Preserve crispness on eyes, eyebrows, lips contour, and hair strands via luminance gradient gate
    luma_approx = (
        0.299 * rgb_u8[..., 0].astype(np.float32)
        + 0.587 * rgb_u8[..., 1].astype(np.float32)
        + 0.114 * rgb_u8[..., 2].astype(np.float32)
    )
    grad = sobel_gradient_magnitude(gaussian_blur_2d(luma_approx, sigma=0.8))
    # Normalize gradient softly (strong edges > ~45 intensity units are structural features, not skin pores).
    # Pre-blurred gradient + smoothstep gate -> sensor noise never punches speckled holes into the mask.
    structural_edge = _smoothstep(24.0, 100.0, grad)
    # Eyes, lashes, brows, lip contours and hair strands keep (almost) full sharpening.
    modulated = combined * (1.0 - 0.80 * structural_edge)

    # Wide Gaussian feather for seamless boundary transitions
    feather_sigma = max(2.5, min(24.0, float(min(h, w)) * 0.018))
    feathered = gaussian_blur_2d(modulated, sigma=feather_sigma)

    # Edge-aware refinement: a guided filter (guide = luminance) snaps the soft mask to real face/background
    # contours, so protection does not bleed as a soft "glow" onto the background or hair beyond the jawline.
    guide_01 = np.clip(luma_approx / 255.0, 0.0, 1.0)
    gf_radius = max(2, int(round(feather_sigma)))
    gf_sub = 2 if min(h, w) >= 8 * gf_radius else 1
    refined = guided_filter_2d(guide_01, feathered, radius=gf_radius, eps=0.012, subsample=gf_sub)
    mask = np.clip(0.55 * feathered + 0.45 * refined, 0.0, 1.0)

    # Hermite (smoothstep) tone curve: zero-slope at 0 and 1 -> C1-continuous ramps, no visible mask rims
    mask = mask * mask * (3.0 - 2.0 * mask)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def denoise_lab_natural(
    rgb_u8: np.ndarray,
    denoise_strength: float,
    skin_mask: Optional[np.ndarray],
    naturalness: float,
    preserve_sr_cues: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform natural split Chroma/Luminance denoising in CIE Lab space:
    - Chroma (a, b): strong edge-guided smoothing removes ugly color blotches without color bleed.
    - Luminance (L): gentle edge-preserving Guided Filter that retains natural photographic grain
      so images never look plastic or airbrushed.
    Returns `(denoised_rgb_u8, original_luma_grain_f32)`.
    """
    lab = rgb_to_lab_f32(rgb_u8)
    L = lab[..., 0]
    a_ch = lab[..., 1]
    b_ch = lab[..., 2]

    guide_01 = np.clip(L / 100.0, 0.0, 1.0)

    # Extract subtle fine organic grain from original L before smoothing
    L_micro_base = box_filter_2d(L, radius=1)
    orig_grain = np.clip(L - L_micro_base, -2.2, 2.2)

    # Tone-adaptive gate measured on locally averaged L (noise-free gate, no speckled decisions).
    # In deep shadows the fine "grain" is overwhelmingly sensor noise, not texture -> attenuate it so the
    # later micro-grain re-injection never re-inflates shadow noise.
    shadow_w = _shadow_weight(L_micro_base)
    orig_grain = (orig_grain * (1.0 - 0.65 * shadow_w)).astype(np.float32)

    if denoise_strength <= 0.01:
        return rgb_u8.copy(), orig_grain

    # 1. Chroma (a/b) denoising — strong against ISO color speckles, guided by L edges
    chroma_radius = 3 if denoise_strength < 0.5 else 5
    chroma_eps = (0.015 + 0.065 * denoise_strength) ** 2
    sub = 2 if min(L.shape[:2]) >= 128 else 1
    a_clean = guided_filter_2d(guide_01, a_ch, radius=chroma_radius, eps=chroma_eps, subsample=sub)
    b_clean = guided_filter_2d(guide_01, b_ch, radius=chroma_radius, eps=chroma_eps, subsample=sub)

    # Shadow chroma blotches are the most visible ISO artefact -> push chroma cleaning toward 100% in shadows
    chroma_base = float(np.clip(0.45 + 0.55 * denoise_strength, 0.0, 1.0))
    chroma_mix = np.clip(chroma_base + (1.0 - chroma_base) * 0.70 * shadow_w, 0.0, 1.0)
    lab[..., 1] = a_ch + chroma_mix * (a_clean - a_ch)
    lab[..., 2] = b_ch + chroma_mix * (b_clean - b_ch)

    # 2. Luminance (L) denoising — conservative & edge-aware to prevent plastic look
    luma_eps = (0.008 + 0.028 * denoise_strength) ** 2
    L_guided = guided_filter_2d(guide_01, L, radius=2, eps=luma_eps, subsample=1)

    # Cap luma smoothing so natural surface micro-texture always survives.
    # When Real-ESRGAN (`preserve_sr_cues=True`) runs next, keep pre-SR luma smoothing minimal so
    # Real-ESRGAN receives all fine high-frequency cues needed to reconstruct crisp edges.
    if preserve_sr_cues:
        base_luma_mix = denoise_strength * 0.12
        cap_map = 0.14 + 0.08 * shadow_w
    else:
        base_luma_mix = denoise_strength * (0.58 - 0.24 * naturalness)
        cap_map = 0.48 + 0.10 * shadow_w
    luma_mix_map = base_luma_mix * (1.0 + 0.55 * shadow_w)
    if skin_mask is not None:
        luma_mix_map = luma_mix_map * (1.0 - 0.20 * skin_mask)
    luma_mix_map = np.clip(luma_mix_map, 0.0, cap_map)

    L_clean = L + luma_mix_map * (L_guided - L)
    lab[..., 0] = np.clip(L_clean, 0.0, 100.0)

    return lab_f32_to_rgb_u8(lab), orig_grain


def _upscale_lanczos_antiringing(src_u8: np.ndarray, scale: int, strength: float = 0.88) -> np.ndarray:
    """
    Upscale RGB image via Lanczos4 while suppressing Gibbs negative-lobe ringing overshoot
    against monotone bilinearly upsampled local 3x3 source min/max bounds.
    Operates strip-by-strip in-place on a single uint8 output buffer to keep peak RAM tiny.
    """
    if scale == 1:
        return src_u8.copy()
    h, w = src_u8.shape[:2]
    up_w, up_h = w * scale, h * scale
    out_u8 = resize_rgb_u8(src_u8, up_w, up_h, method="lanczos")

    if HAS_CV2:
        kernel = np.ones((3, 3), dtype=np.uint8)
        smin_all = cv2.erode(src_u8, kernel, borderType=cv2.BORDER_REFLECT_101).astype(np.float32)
        smax_all = cv2.dilate(src_u8, kernel, borderType=cv2.BORDER_REFLECT_101).astype(np.float32)
    else:
        src_f = src_u8.astype(np.float32)
        smin_all = np.empty_like(src_f)
        smax_all = np.empty_like(src_f)
        for c in range(3):
            smin_all[..., c], smax_all[..., c] = local_min_max_2d(src_f[..., c], radius=1)

    src_strip_h = 256
    halo = 2
    for sy0 in range(0, h, src_strip_h):
        sy1 = min(h, sy0 + src_strip_h)
        ey0 = max(0, sy0 - halo)
        ey1 = min(h, sy1 + halo)
        ext_out_h = (ey1 - ey0) * scale
        top_trim = (sy0 - ey0) * scale
        strip_out_h = (sy1 - sy0) * scale
        oy0, oy1 = sy0 * scale, sy1 * scale

        for c in range(3):
            lanc_c = out_u8[oy0:oy1, :, c].astype(np.float32)
            up_min = resize_float_2d(smin_all[ey0:ey1, :, c], up_w, ext_out_h, bilinear=True)[
                top_trim : top_trim + strip_out_h
            ]
            up_max = resize_float_2d(smax_all[ey0:ey1, :, c], up_w, ext_out_h, bilinear=True)[
                top_trim : top_trim + strip_out_h
            ]
            clamped = np.clip(lanc_c, up_min, up_max)
            blended = strength * clamped + (1.0 - strength) * lanc_c
            out_u8[oy0:oy1, :, c] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)

    return out_u8


def _ibp_guided_upscale_tile(src_tile_u8: np.ndarray, scale: int) -> np.ndarray:
    """
    Deterministic offline super-resolution on a single tile:
    Anti-ringing Lanczos4 initialization + 2-pass Edge-Coherent Iterative Back-Projection (IBP)
    strictly bounded by local source neighborhood range so step edges NEVER produce bright/dark halos.
    Uses in-place float32 operations to keep working RAM tiny.
    """
    th, tw = src_tile_u8.shape[:2]
    up_w, up_h = tw * scale, th * scale
    curr = _upscale_lanczos_antiringing(src_tile_u8, scale, strength=0.90).astype(np.float32)
    src_f = src_tile_u8.astype(np.float32)

    # Precompute monotone source local range bounds to guarantee zero IBP overshoot halos
    up_mins = np.empty_like(curr)
    up_maxs = np.empty_like(curr)
    for c in range(3):
        smin, smax = local_min_max_2d(src_f[..., c], radius=1)
        up_mins[..., c] = np.maximum(0.0, resize_float_2d(smin, up_w, up_h, bilinear=True) - 1.5)
        up_maxs[..., c] = np.minimum(255.0, resize_float_2d(smax, up_w, up_h, bilinear=True) + 1.5)

    # Compute edge-coherence gate on upscaled luminance so flat noisy patches aren't amplified
    luma_up = 0.299 * curr[..., 0] + 0.587 * curr[..., 1] + 0.114 * curr[..., 2]
    grad_up = sobel_gradient_magnitude(luma_up)
    edge_gate = np.clip((grad_up - 10.0) / 55.0, 0.15, 1.0)
    del luma_up, grad_up

    for step_idx in range(2):
        curr_u8 = np.clip(np.rint(curr), 0, 255).astype(np.uint8)
        sim_low = resize_rgb_u8(curr_u8, tw, th, method="area").astype(np.float32)
        del curr_u8
        residual_low = np.clip(src_f - sim_low, -14.0, 14.0)
        del sim_low

        gain = np.float32(0.50 if step_idx == 0 else 0.30)
        # Apply per-channel in-place so no full 3-channel residual/correction copies are allocated
        for c in range(3):
            res_c = resize_float_2d(residual_low[..., c], up_w, up_h, bilinear=True)
            res_c *= gain
            res_c *= edge_gate
            np.clip(res_c, -6.5, 6.5, out=res_c)
            curr[..., c] += res_c
            np.clip(curr[..., c], up_mins[..., c], up_maxs[..., c], out=curr[..., c])
        del residual_low

    return np.clip(np.rint(curr), 0, 255).astype(np.uint8)


def upscale_guided_pyramid_tiled(
    rgb_u8: np.ndarray,
    scale: int,
    tile_size: int = 256,
    overlap: int = 16,
    progress: Optional[SubProgress] = None,
) -> np.ndarray:
    """
    Streaming strip/tile-based super-resolution engine using exact separable 2D raised-cosine feather blending.
    Never allocates full-frame float32 accumulators: working RAM stays < 25 MB even for 6144px 4x upscales!
    """
    if scale == 1:
        return rgb_u8.copy()

    h, w = rgb_u8.shape[:2]
    # Cap tile size at 128 for 4x so single-tile float32 IBP buffers stay < 14 MB
    eff_tile = min(tile_size, 128 if scale >= 4 else 256)
    eff_overlap = min(overlap, 12 if scale >= 4 else 16)
    if h <= eff_tile and w <= eff_tile:
        if progress is not None:
            progress.set_total(1)
            progress.check_cancelled()
        out_single = _ibp_guided_upscale_tile(rgb_u8, scale)
        if progress is not None:
            progress.step()
        return out_single

    ys = _balanced_tile_ranges(h, eff_tile, eff_overlap)
    xs = _balanced_tile_ranges(w, eff_tile, eff_overlap)
    ny, nx = len(ys), len(xs)
    if progress is not None:
        progress.set_total(ny * nx)

    actual_ov_y = (ys[0][1] - ys[1][0]) if ny > 1 else 0
    actual_ov_x = (xs[0][1] - xs[1][0]) if nx > 1 else 0
    ov_ys = actual_ov_y * scale
    ov_xs = actual_ov_x * scale

    ramp_y = _raised_cosine_ramp_1d(ov_ys)[:, None, None] if ov_ys > 0 else None
    ramp_x = _raised_cosine_ramp_1d(ov_xs)[None, :, None] if ov_xs > 0 else None

    out_h, out_w = h * scale, w * scale
    out_u8 = np.empty((out_h, out_w, 3), dtype=np.uint8)
    # float16 row overlap strips keep sub-0.1-LSB precision while halving strip RAM (~3 MB at 6144px 4x)
    prev_row_bot = np.empty((ov_ys, out_w, 3), dtype=np.float16) if ov_ys > 0 else None
    curr_row_bot = np.empty((ov_ys, out_w, 3), dtype=np.float16) if ov_ys > 0 else None

    rf_pad = 4
    rf_out = rf_pad * scale

    for i, (y0, y1) in enumerate(ys):
        prev_right: Optional[np.ndarray] = None
        for j, (x0, x1) in enumerate(xs):
            if progress is not None:
                progress.check_cancelled()

            patch_u8 = _extract_reflect_patch(rgb_u8, y0 - rf_pad, y1 + rf_pad, x0 - rf_pad, x1 + rf_pad)
            sr_padded = _ibp_guided_upscale_tile(patch_u8, scale)
            th_out, tw_out = (y1 - y0) * scale, (x1 - x0) * scale
            sr_tile = sr_padded[rf_out : rf_out + th_out, rf_out : rf_out + tw_out].astype(np.float32)
            del patch_u8, sr_padded

            # 1) Exact separable horizontal raised-cosine feather blend
            if j > 0 and ov_xs > 0 and prev_right is not None and ramp_x is not None:
                sr_tile[:, :ov_xs] = prev_right * (1.0 - ramp_x) + sr_tile[:, :ov_xs] * ramp_x
            if j < nx - 1 and ov_xs > 0:
                prev_right = sr_tile[:, -ov_xs:].copy()
                valid_w = sr_tile.shape[1] - ov_xs
            else:
                prev_right = None
                valid_w = sr_tile.shape[1]
            h_done = sr_tile[:, :valid_w]

            # 2) Exact separable vertical raised-cosine feather blend
            ox0 = x0 * scale
            ox1 = ox0 + valid_w
            if i > 0 and ov_ys > 0 and prev_row_bot is not None and ramp_y is not None:
                prev_f32 = prev_row_bot[:, ox0:ox1].astype(np.float32)
                h_done[:ov_ys, :] = prev_f32 * (1.0 - ramp_y) + h_done[:ov_ys, :] * ramp_y
                del prev_f32
            if i < ny - 1 and ov_ys > 0 and curr_row_bot is not None:
                curr_row_bot[:, ox0:ox1] = h_done[-ov_ys:, :].astype(np.float16)
                valid_h = h_done.shape[0] - ov_ys
            else:
                valid_h = h_done.shape[0]

            oy0 = y0 * scale
            oy1 = oy0 + valid_h
            out_u8[oy0:oy1, ox0:ox1] = np.clip(np.rint(h_done[:valid_h, :]), 0.0, 255.0).astype(np.uint8)
            del sr_tile
            if progress is not None:
                progress.step()

        if ov_ys > 0:
            prev_row_bot, curr_row_bot = curr_row_bot, prev_row_bot

    return out_u8


def _enhance_luminance_halo_free(
    sr_rgb_u8: np.ndarray,
    base_lanczos_u8: np.ndarray,
    orig_grain_low: np.ndarray,
    skin_mask_up: Optional[np.ndarray],
    sharpen: float,
    naturalness: float,
    mode: str,
    scale: int,
    noise_sigma: Optional[float] = None,
    grain_origin: tuple[int, int] = (0, 0),
    is_realesr: bool = False,
    denoise: float = 0.35,
) -> np.ndarray:
    """
    Apply halo-free Guided Filter base-detail sharpening strictly on CIE L channel,
    clamp overshoot against local neighborhood min/max, and preserve Real-ESRGAN structure
    while maintaining natural photographic tone and skin texture.
    """
    lab_sr = rgb_to_lab_f32(sr_rgb_u8)
    lab_base = rgb_to_lab_f32(base_lanczos_u8)

    L_sr = lab_sr[..., 0]
    L_base = lab_base[..., 0]

    # Optional post-Real-ESRGAN flat-area residual noise polish (leaves edges 100% untouched)
    # The "Gürültü Temizleme" slider must have a clearly visible range: 0 = untouched, 1 = smooth flat areas.
    # (Previously it only kicked in above 0.28 at <= 36% strength, so the slider looked dead.)
    if is_realesr and denoise > 0.02:
        grad_sr = sobel_gradient_magnitude(L_sr)
        flat_gate = 1.0 - _smoothstep(3.0 + 4.0 * denoise, 14.0 + 10.0 * denoise, grad_sr)
        guide_dn = np.clip(L_sr / 100.0, 0.0, 1.0)
        L_dn = guided_filter_2d(guide_dn, L_sr, radius=2 + int(round(2 * denoise)), eps=(0.008 + 0.030 * denoise) ** 2, subsample=1)
        L_sr = L_sr + (0.85 * denoise * flat_gate) * (L_dn - L_sr)
        del grad_sr, flat_gate, L_dn

    # Mode-specific natural tuning multipliers
    if mode == "portrait":
        mode_sharp_mult = 0.78
        skin_protect_strength = 0.60
    elif mode == "detail":
        mode_sharp_mult = 1.45
        skin_protect_strength = 0.40
    else:  # "natural"
        mode_sharp_mult = 1.12
        skin_protect_strength = 0.50

    L_work = L_sr.copy()
    L_tone = box_filter_2d(L_sr, radius=1)
    shadow_w = _shadow_weight(L_tone)
    highlight_w = _smoothstep(86.0, 99.0, L_tone)

    if sharpen > 0.005:
        guide_01 = np.clip(L_sr / 100.0, 0.0, 1.0)
        r_fine = 2 if scale <= 2 else 3
        r_mid = 4 if scale == 1 else (6 if scale == 2 else 10)
        L_smooth_fine = guided_filter_2d(guide_01, L_sr, radius=r_fine, eps=0.0028, subsample=1)
        detail_fine = L_sr - L_smooth_fine

        sub_mid = 2 if min(L_sr.shape[:2]) >= 160 else 1
        L_smooth_mid = guided_filter_2d(guide_01, L_smooth_fine, radius=r_mid, eps=0.010, subsample=sub_mid)
        detail_mid = L_smooth_fine - L_smooth_mid

        sigma_n = float(noise_sigma) if noise_sigma is not None else _robust_flat_noise_sigma(detail_fine, L_sr)
        core_t = float(np.clip(0.85 * sigma_n, 0.14, 1.5))
        core_map = core_t * (1.0 + 1.1 * shadow_w)
        d2 = detail_fine * detail_fine
        detail_fine = detail_fine * (d2 / (d2 + core_map * core_map))
        # Dark hair / fabric relief: shadow suppression exists to avoid amplifying sensor noise, but dark
        # curls carry real mid-scale structure well above the noise floor. Where that structure is present,
        # lift the shadow damping and add extra dark-texture clarity so hair strands separate instead of
        # staying a soft dark mass. Flat noisy shadows (no structure) keep the original protection.
        tex_rms = np.sqrt(np.maximum(box_filter_2d(detail_mid * detail_mid, radius=3), 0.0))
        tex_gate = _smoothstep(1.2 * max(sigma_n, 0.15), 3.5 * max(sigma_n, 0.15), tex_rms)
        # Only low-contrast texture qualifies; high-contrast step edges keep full halo protection.
        rmin, rmax = local_min_max_2d(L_sr, radius=3 * max(1, int(scale)))
        tex_gate = tex_gate * (1.0 - _smoothstep(14.0, 26.0, rmax - rmin))
        del rmin, rmax
        shadow_eff = shadow_w * (1.0 - 0.85 * tex_gate)
        dark_clarity = (DARK_TEXTURE_BOOST * tex_gate * shadow_w).astype(np.float32)
        del tex_rms
        detail_mid = detail_mid * (1.0 - 0.50 * shadow_eff + dark_clarity)

        raw_gain = sharpen * mode_sharp_mult * (1.90 - 0.55 * naturalness)
        tone_gain = (1.0 - 0.42 * shadow_eff) * (1.0 - 0.45 * highlight_w)
        if skin_mask_up is not None:
            gain_map = raw_gain * tone_gain * (1.0 - skin_protect_strength * skin_mask_up)
        else:
            gain_map = raw_gain * tone_gain

        # Preserve medium-scale clarity (`detail_mid`) so improvements remain unmistakably visible
        # even at Fit-to-screen ("Sığdır") zoom while `detail_fine` sharpens 100% micro-acutance.
        delta = gain_map * (detail_fine + 0.60 * detail_mid)
        max_delta = 10.5 - 3.6 * naturalness
        delta_clamped = max_delta * np.tanh(delta / max(0.5, max_delta))

        head = np.maximum(100.0 - L_sr, 0.0) * 0.5 + 0.05
        foot = np.maximum(L_sr, 0.0) * 0.5 + 0.05
        knee = np.where(delta_clamped >= 0.0, head, foot)
        delta_clamped = knee * np.tanh(delta_clamped / knee)

        L_candidate = L_sr + delta_clamped

        # Scale-matched local neighborhood overshoot/undershoot clamp (`radius = max(1, scale)`):
        # Covers the true source-pixel neighborhood at 1x/2x/4x so step-edge plateaus stay 100% halo-free
        # while blurred transitions and `detail_mid` clarity sharpen crisply even in Fit ('Sığdır') view!
        clamp_r = max(1, int(scale))
        lmin, lmax = local_min_max_2d(L_sr, radius=clamp_r)
        # The "Netlik" slider widens how far edges may be steepened (0.6 .. ~3.6 L units), so it is visible.
        overshoot_limit = (0.6 + 3.0 * float(sharpen)) * (1.0 - 0.40 * naturalness)
        L_work = np.clip(L_candidate, lmin - overshoot_limit, lmax + overshoot_limit)

        # Dark-texture (hair) local contrast AFTER the tight 2px clamp, bounded by a wider neighbourhood:
        # separates curls/strands at mid scale without creating halos on step edges.
        if DARK_TEXTURE_BOOST > 0.0:
            hair_w = dark_clarity * np.float32(raw_gain * 2.2)
            wmin, wmax = local_min_max_2d(L_sr, radius=3 * clamp_r)
            # Hair is low-contrast texture; high-contrast step edges (silhouettes, text) are excluded so
            # they stay strictly halo-free.
            hair_w = hair_w * (1.0 - _smoothstep(14.0, 26.0, wmax - wmin))
            clar = np.clip(hair_w * detail_mid, -4.0, 4.0)
            L_work = np.clip(L_work + clar, wmin, wmax)
            del clar, wmin, wmax, hair_w

    # Preserve Real-ESRGAN's sharp reconstructed geometry (`base_blend_weight <= 12%` even at 100% naturalness!)
    nat = float(np.clip(naturalness, 0.0, 1.0))
    # "Doğallık Koruma" = how much of the photo's own texture (pores, hair micro-detail, fabric) replaces the
    # painted, plasticky Real-ESRGAN surface. Strong structural edges keep most of the Real-ESRGAN crispness,
    # so a high value looks natural without going blurry. (Previously <= 12%: the slider barely did anything.)
    if is_realesr:
        edge_base = _smoothstep(4.0, 20.0, sobel_gradient_magnitude(L_base))
        base_blend_weight = (0.55 * (nat**1.5)) * (1.0 - 0.65 * edge_base)
        del edge_base
    else:
        base_blend_weight = 0.08 + 0.26 * (nat**1.5)

    if skin_mask_up is not None:
        blend_map = np.clip(base_blend_weight + 0.15 * nat * skin_mask_up, 0.0, 0.65)
    else:
        blend_map = base_blend_weight

    L_blended = (1.0 - blend_map) * L_work + blend_map * L_base

    # Re-inject subtle original organic micro-grain so surfaces never look plastic
    if nat > 0.05:
        h_out, w_out = L_blended.shape[:2]
        grain_up = (
            resize_float_2d(orig_grain_low, w_out, h_out, bilinear=True)
            if (orig_grain_low.shape[0] != h_out or orig_grain_low.shape[1] != w_out)
            else orig_grain_low
        )
        if scale > 1:
            # Bilinear-upsampled grain is blotchy & low-frequency (its spectrum shrinks by `scale`), which reads
            # as "mushy" AI texture. Keep its structure-correlated part, and restore the lost high frequencies with
            # position-addressed synthetic grain whose LOCAL amplitude follows the original grain energy.
            local_rms = np.sqrt(np.maximum(box_filter_2d(grain_up * grain_up, radius=max(2, scale)), 0.0))
            energy_comp = 1.35 if scale == 2 else 1.55  # compensates bilinear variance loss of white grain
            synth = _hash_grain_2d(int(grain_origin[0]), int(grain_origin[1]), h_out, w_out)
            grain_field = 0.55 * grain_up + 0.60 * energy_comp * local_rms * synth
            grain_field = np.clip(grain_field, -2.6, 2.6)
        else:
            grain_field = grain_up
        # Film-like tonal response: grain peaks in midtones, fades in deep shadows (noise) and near white (clipping)
        tone_gate = np.clip(
            _smoothstep(4.0, 30.0, L_blended) * (1.0 - _smoothstep(80.0, 98.0, L_blended)), 0.10, 1.0
        )
        grain_amount = 0.22 * nat
        if skin_mask_up is not None:
            # Skin is where denoise + baseline blending smooth most -> keep a touch more pore-scale texture
            grain_amount = grain_amount * (1.0 + 0.25 * skin_mask_up)
        L_blended = L_blended + grain_amount * tone_gate * grain_field

    # Soft highlight/shadow roll-off protection against clipping
    lab_out = lab_sr.copy()
    lab_out[..., 0] = np.clip(L_blended, 0.0, 100.0)
    chroma_sr_w = 0.85 if is_realesr else 0.50
    lab_out[..., 1] = chroma_sr_w * lab_sr[..., 1] + (1.0 - chroma_sr_w) * lab_base[..., 1]
    lab_out[..., 2] = chroma_sr_w * lab_sr[..., 2] + (1.0 - chroma_sr_w) * lab_base[..., 2]

    # Vibrance ("canlılık"): lift muted colours more than already-saturated ones, protect skin tones so faces
    # never turn orange. Stronger when naturalness is low. `LOKAL_VIBRANCE=0` disables.
    if VIBRANCE > 0.0:
        c = np.hypot(lab_out[..., 1], lab_out[..., 2])
        gain = VIBRANCE * (1.0 - 0.5 * nat) * np.clip(1.0 - c / 55.0, 0.0, 1.0)
        if skin_mask_up is not None:
            gain = gain * (1.0 - 0.75 * skin_mask_up)
        lab_out[..., 1] *= 1.0 + gain
        lab_out[..., 2] *= 1.0 + gain
        del c, gain

    return lab_f32_to_rgb_u8(lab_out)


def enhance_image_bytes(
    raw_bytes: bytes,
    scale: int = 2,
    mode: str = "natural",
    denoise: float = 0.35,
    sharpen: float = 0.30,
    naturalness: float = 0.75,
    face_protect: bool = True,
    output_format: str = "png",
    jpeg_quality: int = 92,
    job_id: str = "",
) -> EnhanceResult:
    """
    Full end-to-end natural image enhancement & super-resolution pipeline.
    Safe to run inside a worker thread (`asyncio.to_thread`):
    - Serialized with `_ENHANCE_LOCK` + explicit `gc.collect()` before/after to avoid commit-RAM spikes.
    - Single full-res buffer (`sr_rgb`): Step 4/5 writes enhanced strips directly in-place using `prev_raw_tail`.
    - Supports real-time progress reporting (`/api/enhance-progress`) and immediate cancellation (`/api/enhance-cancel`).
    """
    t0 = time.perf_counter()

    if scale not in VALID_SCALES:
        raise ValueError(f"Geçersiz büyütme ölçeği ({scale}). Desteklenen değerler: 1, 2, 4.")

    mode_clean = (mode or "natural").strip().lower()
    if mode_clean not in VALID_MODES:
        raise ValueError(f"Geçersiz mod ({mode}). Desteklenen modlar: natural, detail, portrait.")

    denoise_v = float(np.clip(denoise, 0.0, 1.0))
    sharpen_v = float(np.clip(sharpen, 0.0, 1.0))
    naturalness_v = float(np.clip(naturalness, 0.0, 1.0))

    prog = JobProgress(job_id)
    if prog.active and job_registry.get(prog.job_id)["status"] == "unknown":
        job_registry.register(prog.job_id)

    # Wait for the single-job enhancement lock while staying immediately responsive to cancel requests
    acquired = False
    while not acquired:
        prog.check_cancelled()
        acquired = _ENHANCE_LOCK.acquire(timeout=0.25)

    try:
        gc.collect()
        prog.check_cancelled()
        prog.update(status="running", pct=3, stage="Görsel çözümleniyor...")

        decoded = decode_image(raw_bytes)
        rgb = decoded.rgb
        alpha = decoded.alpha
        src_h, src_w = rgb.shape[:2]

        # Guard against extreme 4x memory exhaustion on 2GB hardware while keeping exact `w*scale, h*scale`
        # for standard inputs (up to 6144px side / 25 MP output, preserving full 1440x1080 -> 4x = 24.88 MP).
        target_w = src_w * scale
        target_h = src_h * scale
        pre_downscaled = False
        if target_w > MAX_OUTPUT_SIDE or target_h > MAX_OUTPUT_SIDE or (target_w * target_h) > MAX_OUTPUT_PIXELS:
            ratio_side = float(MAX_OUTPUT_SIDE) / float(max(target_w, target_h))
            ratio_px = float(np.sqrt(float(MAX_OUTPUT_PIXELS) / float(target_w * target_h)))
            cap_ratio = min(ratio_side, ratio_px)
            target_w = max(1, int(round(target_w * cap_ratio)))
            target_h = max(1, int(round(target_h * cap_ratio)))
            eff_src_w = max(1, target_w // scale)
            eff_src_h = max(1, target_h // scale)
            rgb = resize_rgb_u8(rgb, eff_src_w, eff_src_h, method="area")
            if alpha is not None:
                alpha_pil = Image.fromarray(alpha, mode="L").resize(
                    (eff_src_w, eff_src_h), resample=Image.Resampling.BOX
                )
                alpha = np.asarray(alpha_pil, dtype=np.uint8)
            pre_downscaled = True

        prog.check_cancelled()

        # Step 1: Face detection & smooth YCrCb skin-tone protection mask
        faces = detect_faces(rgb) if (face_protect or mode_clean == "portrait") else []
        faces_count = len(faces)
        skin_mask: Optional[np.ndarray] = None
        if face_protect:
            skin_mask = build_face_skin_protection_mask(rgb, faces, mode=mode_clean)

        has_realesr = onnx_manager.has_realesrgan() and (
            onnx_manager.realesr_fits(*rgb.shape[:2]) or onnx_manager.realesr_can_proxy(*rgb.shape[:2])
        )

        # Step 2: Natural CIE Lab Chroma/Luma split denoising
        prog.check_cancelled()
        prog.update(pct=8, stage="Gürültü temizleniyor...")
        clean_rgb, orig_grain = denoise_lab_natural(
            rgb_u8=rgb,
            denoise_strength=denoise_v,
            skin_mask=skin_mask,
            naturalness=naturalness_v,
            preserve_sr_cues=has_realesr,
        )
        del rgb, decoded

        # Step 3: Super-Resolution upscaling (1x / 2x / 4x).
        # Keep small `clean_rgb` (~4.5 MB) and compute Lanczos4 natural baseline per-strip in Step 4/5
        # instead of holding a second full-resolution RGB buffer in memory.
        prog.check_cancelled()
        cur_h, cur_w = clean_rgb.shape[:2]
        up_w, up_h = cur_w * scale, cur_h * scale

        engine_used = "opencv-guided-pyramid-lanczos4" if HAS_CV2 else "numpy-guided-pyramid-lanczos4"

        sr_prog = SubProgress(prog, 15.0, 80.0, "Real-ESRGAN işleniyor ({done}/{total} kare)...")
        onnx_res = onnx_manager.upscale_rgb(clean_rgb, scale=scale, progress=sr_prog)
        if onnx_res is not None:
            sr_rgb, engine_used = onnx_res
        elif scale == 1:
            sr_rgb = clean_rgb.copy()
        else:
            pyr_prog = SubProgress(prog, 15.0, 80.0, "Süper çözünürlük işleniyor ({done}/{total} kare)...")
            sr_rgb = upscale_guided_pyramid_tiled(
                clean_rgb, scale=scale, tile_size=256, overlap=16, progress=pyr_prog
            )

        is_realesr = "realesr" in engine_used.lower()
        prog.check_cancelled()

        # Step 4 & 5: Halo-free L-channel Guided detail enhancement + scale-aware overshoot clamp
        # Writes directly in-place into `sr_rgb` (preserving `prev_raw_tail` rows for upper-halo reads)
        # so peak full-res memory stays at 1 single uint8 frame instead of 3!
        r_fine = 2 if scale <= 2 else 3
        global_noise_sigma = _estimate_global_luma_noise_sigma(sr_rgb, r_fine=r_fine) if sharpen_v > 0.005 else 0.35

        prog.update(pct=80, stage="Doğal detay ve cilt koruması uygulanıyor...")

        if up_w * up_h > 400_000:
            strip_src_h = max(48, (256 // scale) & ~1)
            src_halo = 24 if scale == 1 else (16 if scale == 2 else 12)
            strip_starts = list(range(0, cur_h, strip_src_h))
            enh_prog = SubProgress(prog, 80.0, 93.0, "Doğal detay ve cilt koruması uygulanıyor...")
            enh_prog.set_total(len(strip_starts))

            prev_raw_tail: Optional[np.ndarray] = None
            for sy0 in strip_starts:
                prog.check_cancelled()
                sy1 = min(cur_h, sy0 + strip_src_h)
                ey0 = max(0, sy0 - src_halo)
                ey1 = min(cur_h, sy1 + src_halo)

                oy0, oy1 = sy0 * scale, sy1 * scale
                eoy0, eoy1 = ey0 * scale, ey1 * scale
                ext_out_h = eoy1 - eoy0
                top_trim = oy0 - eoy0

                # Assemble extended raw SR strip: top halo comes from preserved `prev_raw_tail`
                # because `sr_rgb[:oy0]` has already been overwritten in-place by earlier strips!
                if top_trim > 0 and prev_raw_tail is not None:
                    sr_ext = np.concatenate([prev_raw_tail[-top_trim:], sr_rgb[oy0:eoy1]], axis=0)
                else:
                    sr_ext = sr_rgb[eoy0:eoy1]

                # Save raw tail rows for the next strip BEFORE overwriting `sr_rgb[oy0:oy1]` in-place
                if sy1 < cur_h:
                    next_halo_out = min(oy1, src_halo * scale)
                    end_in_ext = oy1 - eoy0
                    next_tail: Optional[np.ndarray] = sr_ext[end_in_ext - next_halo_out : end_in_ext].copy()
                else:
                    next_tail = None

                base_lanc_ext = (
                    _upscale_lanczos_antiringing(clean_rgb[ey0:ey1], scale=scale)
                    if scale > 1
                    else clean_rgb[ey0:ey1]
                )
                sk_ext = (
                    resize_float_2d(skin_mask[ey0:ey1], up_w, ext_out_h, bilinear=True)
                    if (skin_mask is not None and scale > 1)
                    else (skin_mask[ey0:ey1] if skin_mask is not None else None)
                )

                enh_ext = _enhance_luminance_halo_free(
                    sr_rgb_u8=sr_ext,
                    base_lanczos_u8=base_lanc_ext,
                    orig_grain_low=orig_grain[ey0:ey1],
                    skin_mask_up=sk_ext,
                    sharpen=sharpen_v,
                    naturalness=naturalness_v,
                    mode=mode_clean,
                    scale=scale,
                    noise_sigma=global_noise_sigma,
                    grain_origin=(eoy0, 0),
                    is_realesr=is_realesr,
                    denoise=denoise_v,
                )
                sr_rgb[oy0:oy1] = enh_ext[top_trim : top_trim + (oy1 - oy0)]
                prev_raw_tail = next_tail
                del sr_ext, base_lanc_ext, sk_ext, enh_ext
                enh_prog.step()

            del prev_raw_tail
            final_rgb = sr_rgb
        else:
            prog.check_cancelled()
            base_lanc_small = _upscale_lanczos_antiringing(clean_rgb, scale=scale) if scale > 1 else clean_rgb
            skin_mask_up = (
                resize_float_2d(skin_mask, up_w, up_h, bilinear=True)
                if (skin_mask is not None and scale > 1)
                else skin_mask
            )
            final_rgb = _enhance_luminance_halo_free(
                sr_rgb_u8=sr_rgb,
                base_lanczos_u8=base_lanc_small,
                orig_grain_low=orig_grain,
                skin_mask_up=skin_mask_up,
                sharpen=sharpen_v,
                naturalness=naturalness_v,
                mode=mode_clean,
                scale=scale,
                noise_sigma=global_noise_sigma,
                grain_origin=(0, 0),
                is_realesr=is_realesr,
                denoise=denoise_v,
            )
            del base_lanc_small, skin_mask_up, sr_rgb

        del clean_rgb, orig_grain, skin_mask

        if pre_downscaled and (final_rgb.shape[1] != target_w or final_rgb.shape[0] != target_h):
            final_rgb = resize_rgb_u8(final_rgb, target_w, target_h, method="lanczos")

        # Step 6: Dedicated blind face restoration (GFPGAN/GPEN) for blurry faces, only when a face exists.
        # Runs on the final output so eyes/lashes/lips are re-drawn at full output resolution.
        face_warning = ""
        if (
            face_restore.FACE_RESTORE_ENABLED
            and not face_restore.is_available()
            and face_restore.detect_face_landmarks(final_rgb)
        ):
            # First photo with a face: fetch GFPGAN from TencentARC's official release and convert it once.
            if not face_restore.ensure_model(lambda msg: prog.update(stage=msg)):
                face_warning = (
                    "Yüz onarım modeli hazırlanamadı (internet/bellek). Fotoğraf yüz onarımı olmadan işlendi; "
                    "uygulamayı yeniden başlatıp tekrar deneyin."
                )
        if face_restore.is_available():
            prog.check_cancelled()
            prog.update(pct=93, stage="Yüzler netleştiriliyor (GFPGAN)...")
            try:
                # Never silently skip: wait (with a visible status) until enough memory is free.
                # Bounded wait (60 s), then try anyway: a real MemoryError is retried by the patient wrapper,
                # so the face step is never skipped silently and the request can never hang forever.
                waited = 0
                while waited < 60 and not face_restore.has_enough_memory():
                    prog.check_cancelled()
                    prog.update(
                        stage=f"Bellek bekleniyor (yüz onarımı için) — {waited} sn. İşlem sürüyor, diğer programları kapatmak hızlandırır."
                    )
                    gc.collect()
                    time.sleep(2.0)
                    waited += 2
                # ONNX Runtime reports out-of-memory as a RuntimeException ("bad allocation"), not MemoryError.
                # Retry the face step a few times with growing waits; if RAM never frees up, deliver the photo
                # WITH a clearly visible warning instead of failing the whole job (HTTP 500).
                for attempt in range(1, 5):
                    try:
                        n_restored = face_restore.restore_faces_inplace(
                            final_rgb, strength=face_restore.strength_for(naturalness_v, mode_clean)
                        )
                        if n_restored > 0:
                            engine_used = engine_used + "+face-restore"
                        break
                    except (MemoryError, RuntimeError) as exc:
                        msg = str(exc).lower()
                        if not isinstance(exc, MemoryError) and "alloc" not in msg and "memory" not in msg:
                            raise
                        face_restore.release_session()
                        gc.collect()
                        if attempt == 4:
                            face_warning = (
                                "Yüz onarımı bellek yetersizliği nedeniyle yapılamadı. Diğer programları kapatıp "
                                "tekrar netleştirin."
                            )
                            break
                        for remaining in range(15 * attempt, 0, -1):
                            prog.check_cancelled()
                            prog.update(
                                stage=f"Bellek yetersiz (yüz onarımı), {remaining} sn sonra tekrar denenecek ({attempt}/3)"
                            )
                            time.sleep(1.0)
            finally:
                face_restore.release_session()

        # Upscale alpha channel cleanly if present
        final_alpha: Optional[np.ndarray] = None
        if alpha is not None:
            out_h, out_w = final_rgb.shape[:2]
            if alpha.shape[1] != out_w or alpha.shape[0] != out_h:
                alpha_pil = Image.fromarray(alpha, mode="L").resize((out_w, out_h), resample=Image.Resampling.LANCZOS)
                final_alpha = np.asarray(alpha_pil, dtype=np.uint8)
            else:
                final_alpha = alpha

        prog.check_cancelled()
        prog.update(pct=95, stage="Görsel kodlanıyor...")

        out_bytes, media_type = encode_image(
            rgb=final_rgb,
            alpha=final_alpha,
            output_format=output_format,
            jpeg_quality=jpeg_quality,
        )

        out_w_final = int(final_rgb.shape[1])
        out_h_final = int(final_rgb.shape[0])
        del final_rgb, final_alpha

        elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
        prog.update(status="done", pct=100, stage="Tamamlandı.")
        return EnhanceResult(
            image_bytes=out_bytes,
            media_type=media_type,
            output_width=out_w_final,
            output_height=out_h_final,
            engine_used=engine_used,
            faces_protected=faces_count,
            process_ms=elapsed_ms,
            warning=face_warning,
        )
    except EnhanceCancelledError:
        prog.update(status="cancelled", stage="İptal edildi.")
        raise
    except Exception as exc:
        prog.update(status="error", stage=f"Hata: {exc}")
        raise
    finally:
        _ENHANCE_LOCK.release()
        gc.collect()


PATIENT_MAX_ATTEMPTS = int(os.environ.get("LOKAL_MEM_RETRIES", "8"))


def enhance_image_bytes_patient(**kwargs) -> EnhanceResult:
    """
    `enhance_image_bytes` that never gives up just because RAM is momentarily short: on MemoryError it frees
    memory, shows "Bellek bekleniyor..." in the job progress, waits and retries (the user can still cancel).
    Only after `LOKAL_MEM_RETRIES` attempts does it raise, so the UI shows a real error, never a fake result.
    """
    from .jobs import job_registry

    job_id = str(kwargs.get("job_id") or "")
    attempt = 0
    while True:
        attempt += 1
        try:
            return enhance_image_bytes(**kwargs)
        except MemoryError:
            if attempt >= PATIENT_MAX_ATTEMPTS:
                raise
            gc.collect()
            wait_s = min(60, 10 * attempt)
            for remaining in range(wait_s, 0, -1):
                if job_id and job_registry.is_cancelled(job_id):
                    raise EnhanceCancelledError(f"İşlem iptal edildi ({job_id}).")
                if job_id:
                    job_registry.update(
                        job_id,
                        status="running",
                        stage=(
                            f"Bellek yetersiz — boşalması bekleniyor, {remaining} sn sonra yeniden denenecek "
                            f"(deneme {attempt + 1}/{PATIENT_MAX_ATTEMPTS}). İşlem iptal edilmedi."
                        ),
                    )
                time.sleep(1.0)
