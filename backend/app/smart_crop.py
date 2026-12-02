"""Modül 1 — Yüz ve Saliency Ağırlıklı Akıllı Kırpma Motoru (`smart_crop.py`).

Hedef en-boy oranına (`target_width`, `target_height`) uygun maksimum çözünürlüklü kırpma
dikdörtgenini (`x, y, width, height`) ve odak noktasını (`focus_point`) hesaplar:
- Yüzleri (ve saç/çene payını) asla kesmez; tam kapsama + üst-üçte-bir portre kompozisyonunu ödüllendirir.
- Yüz olmadığında kenar yoğunluğu (Sobel), yerel kontrast (DoG) ve çerçeve kenarı arka plan renk farkı
  üzerinden ana nesneyi bularak nesne sınırını kesmeyecek en iyi kadrajı seçer.
"""

from __future__ import annotations

import numpy as np

from .image_io import decode_image
from .vision_ops import (
    box_filter_2d,
    detect_faces,
    gaussian_blur_2d,
    resize_rgb_u8,
    rgb_to_lab_f32,
    sobel_gradient_magnitude,
)


def _compute_saliency_map(rgb_small: np.ndarray) -> np.ndarray:
    """
    Build normalized [0, 1] visual saliency map combining:
    1. Sobel edge energy (in-focus foreground structure)
    2. Difference-of-Gaussians local contrast
    3. Border-background CIE Lab color distinctiveness (isolates main foreground object)
    4. Mild central composition prior (tie-breaker on uniform scenes)
    """
    sh, sw = rgb_small.shape[:2]
    lab = rgb_to_lab_f32(rgb_small)
    L = lab[..., 0]

    # 1. Edge magnitude
    edges = sobel_gradient_magnitude(L)
    edges_smooth = box_filter_2d(edges, radius=max(1, min(sh, sw) // 40))
    e_max = float(np.percentile(edges_smooth, 99.0)) + 1e-5
    edge_cue = np.clip(edges_smooth / e_max, 0.0, 1.0)

    # 2. Multi-scale local contrast (DoG)
    g_fine = gaussian_blur_2d(L, sigma=1.2)
    g_coarse = gaussian_blur_2d(L, sigma=max(4.0, min(sh, sw) * 0.08))
    dog = np.abs(g_fine - g_coarse)
    d_max = float(np.percentile(dog, 99.0)) + 1e-5
    contrast_cue = np.clip(dog / d_max, 0.0, 1.0)

    # 3. Foreground distinctiveness relative to outer frame border median Lab color
    border_pad = max(2, min(sh, sw) // 20)
    border_pixels = np.concatenate(
        [
            lab[:border_pad, :, :].reshape(-1, 3),
            lab[-border_pad:, :, :].reshape(-1, 3),
            lab[:, :border_pad, :].reshape(-1, 3),
            lab[:, -border_pad:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0)
    dL = lab[..., 0] - float(bg_median[0])
    da = lab[..., 1] - float(bg_median[1])
    db = lab[..., 2] - float(bg_median[2])
    bg_dist = np.sqrt(dL * dL + 1.6 * (da * da + db * db)).astype(np.float32)
    bg_dist_smooth = box_filter_2d(bg_dist, radius=max(1, min(sh, sw) // 36))
    b_max = float(np.percentile(bg_dist_smooth, 99.0)) + 1e-5
    fg_cue = np.clip(bg_dist_smooth / b_max, 0.0, 1.0)

    # Combine structural & foreground cues
    raw_sal = 0.36 * edge_cue + 0.24 * contrast_cue + 0.40 * fg_cue

    # 4. Gentle spatial center / rule-of-thirds prior (only breaks ties; never overrides real subjects)
    yy = (np.arange(sh, dtype=np.float32) + 0.5) / float(sh)
    xx = (np.arange(sw, dtype=np.float32) + 0.5) / float(sw)
    center_prior = 0.86 + 0.14 * np.exp(-(((xx[None, :] - 0.5) / 0.42) ** 2 + ((yy[:, None] - 0.46) / 0.44) ** 2))

    sal = raw_sal * center_prior.astype(np.float32)
    s_max = float(sal.max())
    if s_max > 1e-6:
        sal /= s_max
    return sal.astype(np.float32)


def _integral_image_2d(arr: np.ndarray) -> np.ndarray:
    """Compute (H+1, W+1) float64 summed-area table."""
    h, w = arr.shape[:2]
    ii = np.zeros((h + 1, w + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(arr.astype(np.float64), axis=0), axis=1)
    return ii


def _rect_sum(ii: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])


def _score_face_protection(
    cx: int,
    cy: int,
    cw: int,
    ch: int,
    src_w: int,
    src_h: int,
    faces: list[tuple[int, int, int, int]],
) -> float:
    """
    Strongly reward full face + headroom containment and heavily penalize slicing through any face.
    """
    if not faces:
        return 0.0

    score = 0.0
    cx1, cy1 = cx + cw, cy + ch

    for fx, fy, fw, fh in faces:
        face_area = float(max(1, fw * fh))
        weight = np.sqrt(face_area / float(max(1, src_w * src_h))) + 0.5

        # Core face containment check
        ix0, iy0 = max(cx, fx), max(cy, fy)
        ix1, iy1 = min(cx1, fx + fw), min(cy1, fy + fh)
        inter_core = float(max(0, ix1 - ix0) * max(0, iy1 - iy0))
        core_frac = inter_core / face_area

        if core_frac >= 0.995:
            score += 60.0 * weight
        else:
            # Steep penalty for cutting any part of a face
            score += (35.0 * core_frac - 95.0 * (1.0 - core_frac)) * weight

        # Headroom + chin cushion check (hair top & chin shouldn't touch frame edge tightly)
        px0 = max(0, int(round(fx - 0.14 * fw)))
        py0 = max(0, int(round(fy - 0.24 * fh)))
        px1 = min(src_w, int(round(fx + 1.14 * fw)))
        py1 = min(src_h, int(round(fy + 1.16 * fh)))
        pad_area = float(max(1, (px1 - px0) * (py1 - py0)))
        pix0, piy0 = max(cx, px0), max(cy, py0)
        pix1, piy1 = min(cx1, px1), min(cy1, py1)
        pad_frac = float(max(0, pix1 - pix0) * max(0, piy1 - piy0)) / pad_area
        score += 18.0 * pad_frac * weight

        # Explicit headroom: protect hair/forehead with breathing space above the head and
        # keep a chin cushion below it, so no aspect ratio (4:5, 3:4, 9:16, 1:1) slices the crown or jaw.
        hair_allow = 0.34 * fh  # typical hair/forehead extent above the detected face box
        chin_allow = 0.20 * fh  # jaw/neck cushion below the face box
        headroom = float(fy - cy)  # gap between crop top edge and face top
        chinroom = float(cy1 - (fy + fh))  # gap between face bottom and crop bottom edge
        if headroom < hair_allow:
            # Crop edge intrudes into the hair/forehead region -> strong penalty scaling with intrusion
            score -= 40.0 * ((hair_allow - headroom) / max(1.0, hair_allow)) * weight
        else:
            # Reward comfortable headroom around ~0.9*fh, then taper so the face is not pushed too low
            ideal_top = 0.9 * fh
            norm_top = min(headroom, ideal_top * 1.9) / max(1.0, ideal_top)
            score += 15.0 * float(np.exp(-(((norm_top - 1.0) / 0.7) ** 2))) * weight
        if chinroom < chin_allow:
            score -= 22.0 * ((chin_allow - chinroom) / max(1.0, chin_allow)) * weight

        # Balanced portrait framing bonus (eyes slightly above vertical center, horizontally centered)
        face_cx = (fx + 0.5 * fw - cx) / float(max(1, cw))
        face_cy = (fy + 0.42 * fh - cy) / float(max(1, ch))
        if 0.0 <= face_cx <= 1.0 and 0.0 <= face_cy <= 1.0:
            framing = np.exp(-(((face_cx - 0.5) / 0.35) ** 2 + ((face_cy - 0.38) / 0.32) ** 2))
            score += 6.0 * float(framing) * weight

    return score


def compute_smart_crop_bytes(
    raw_bytes: bytes,
    target_width: int,
    target_height: int,
) -> dict:
    """
    Compute optimal aspect-matched crop rectangle and normalized focus point from raw image bytes.
    """
    if target_width < 1 or target_height < 1:
        raise ValueError("Hedef genişlik ve yükseklik en az 1 piksel olmalıdır.")

    decoded = decode_image(raw_bytes)
    rgb = decoded.rgb
    src_h, src_w = rgb.shape[:2]

    faces = detect_faces(rgb)

    # Compute saliency map on fast downsampled grid (<= 260px longest side)
    max_sal_side = 260
    sal_scale = min(1.0, float(max_sal_side) / float(max(src_h, src_w)))
    sw = max(8, int(round(src_w * sal_scale)))
    sh = max(8, int(round(src_h * sal_scale)))
    small_rgb = resize_rgb_u8(rgb, sw, sh, method="area") if sal_scale < 1.0 else rgb

    sal_map = _compute_saliency_map(small_rgb)
    sal_ii = _integral_image_2d(sal_map)
    total_sal = max(1e-6, _rect_sum(sal_ii, 0, 0, sw, sh))

    target_aspect = float(target_width) / float(target_height)
    src_aspect = float(src_w) / float(src_h)

    if src_aspect > target_aspect:
        crop_h = src_h
        crop_w = max(1, min(src_w, int(round(src_h * target_aspect))))
        slide_horizontal = True
    else:
        crop_w = src_w
        crop_h = max(1, min(src_h, int(round(src_w / target_aspect))))
        slide_horizontal = False

    best_x = (src_w - crop_w) // 2
    best_y = (src_h - crop_h) // 2

    max_offset = (src_w - crop_w) if slide_horizontal else (src_h - crop_h)
    if max_offset > 0:
        # Candidate offsets: dense grid (~160 steps) + exact face-centered anchors
        step = max(1, max_offset // 160)
        candidates = set(range(0, max_offset + 1, step))
        candidates.add(max_offset)
        candidates.add(max_offset // 2)

        for fx, fy, fw, fh in faces:
            if slide_horizontal:
                anchor = int(round(fx + 0.5 * fw - 0.5 * crop_w))
            else:
                anchor = int(round(fy + 0.42 * fh - 0.38 * crop_h))
            candidates.add(int(np.clip(anchor, 0, max_offset)))

        best_score = -1e18
        for offset in sorted(candidates):
            cx = offset if slide_horizontal else 0
            cy = 0 if slide_horizontal else offset

            # Map candidate rectangle to saliency grid
            sx0 = int(np.clip(round(cx * sal_scale), 0, sw - 1))
            sy0 = int(np.clip(round(cy * sal_scale), 0, sh - 1))
            sx1 = int(np.clip(round((cx + crop_w) * sal_scale), sx0 + 1, sw))
            sy1 = int(np.clip(round((cy + crop_h) * sal_scale), sy0 + 1, sh))

            sal_inside = _rect_sum(sal_ii, sx0, sy0, sx1, sy1) / total_sal

            # Boundary-cut penalty: avoid slicing straight through a high-saliency object edge
            edge_cut_penalty = 0.0
            band = max(1, min(sw, sh) // 50)
            if slide_horizontal:
                if sx0 > 0:
                    edge_cut_penalty += float(np.mean(sal_map[sy0:sy1, max(0, sx0 - band) : min(sw, sx0 + band)]))
                if sx1 < sw:
                    edge_cut_penalty += float(np.mean(sal_map[sy0:sy1, max(0, sx1 - band) : min(sw, sx1 + band)]))
            else:
                if sy0 > 0:
                    edge_cut_penalty += float(np.mean(sal_map[max(0, sy0 - band) : min(sh, sy0 + band), sx0:sx1]))
                if sy1 < sh:
                    edge_cut_penalty += float(np.mean(sal_map[max(0, sy1 - band) : min(sh, sy1 + band), sx0:sx1]))

            face_score = _score_face_protection(cx, cy, crop_w, crop_h, src_w, src_h, faces)
            total_score = 12.0 * sal_inside - 1.4 * edge_cut_penalty + face_score

            if total_score > best_score:
                best_score = total_score
                best_x = cx
                best_y = cy

    # Compute normalized focus point in [0.0, 1.0] relative to source dimensions
    if faces:
        total_w = 0.0
        acc_fx = 0.0
        acc_fy = 0.0
        for fx, fy, fw, fh in faces:
            area_w = float(max(1, fw * fh))
            acc_fx += (fx + 0.5 * fw) * area_w
            acc_fy += (fy + 0.45 * fh) * area_w
            total_w += area_w
        focus_x = float(np.clip((acc_fx / total_w) / float(src_w), 0.0, 1.0))
        focus_y = float(np.clip((acc_fy / total_w) / float(src_h), 0.0, 1.0))
    else:
        sx0 = int(np.clip(round(best_x * sal_scale), 0, sw - 1))
        sy0 = int(np.clip(round(best_y * sal_scale), 0, sh - 1))
        sx1 = int(np.clip(round((best_x + crop_w) * sal_scale), sx0 + 1, sw))
        sy1 = int(np.clip(round((best_y + crop_h) * sal_scale), sy0 + 1, sh))
        sub_sal = sal_map[sy0:sy1, sx0:sx1]
        # Focus on top-salient peak region rather than uniform background average
        thresh = float(np.percentile(sub_sal, 82.0))
        peak_weights = np.maximum(sub_sal - thresh * 0.85, 0.0) ** 2
        w_sum = float(peak_weights.sum())
        if w_sum > 1e-6:
            yy, xx = np.mgrid[sy0:sy1, sx0:sx1]
            cx_sal = float((xx * peak_weights).sum() / w_sum + 0.5) / float(sw)
            cy_sal = float((yy * peak_weights).sum() / w_sum + 0.5) / float(sh)
            focus_x = float(np.clip(cx_sal, 0.0, 1.0))
            focus_y = float(np.clip(cy_sal, 0.0, 1.0))
        else:
            focus_x = round((best_x + 0.5 * crop_w) / float(src_w), 4)
            focus_y = round((best_y + 0.5 * crop_h) / float(src_h), 4)

    return {
        "crop": {
            "x": int(best_x),
            "y": int(best_y),
            "width": int(crop_w),
            "height": int(crop_h),
        },
        "focus_point": {
            "x": round(float(focus_x), 4),
            "y": round(float(focus_y), 4),
        },
        "faces_detected": int(len(faces)),
        "source_size": {
            "width": int(src_w),
            "height": int(src_h),
        },
    }
