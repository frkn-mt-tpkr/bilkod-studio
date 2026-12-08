"""
Photo enhancement pipeline (two controls only):

1. DAT-2 super-resolution (`sr_engine`) creates the detail.
2. "Netlik gücü" blends between a plain upscale (0) and the AI result (default 80); above 80 adds extra
   halo-free crispness.
3. "Yüz belirginleştirme" restores detected faces with RestoreFormer++ (`face_restore`); 0 turns it off.

No step is ever skipped silently: out of memory means "wait and retry".
"""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import face_restore
from .image_io import decode_image, encode_image
from .jobs import EnhanceCancelledError, JobProgress, job_registry
from .sr_engine import is_memory_error, upscaler, wait_with_status
from .vision_ops import resize_rgb_u8

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

MAX_OUTPUT_SIDE = 6144
MAX_OUTPUT_PIXELS = 25_000_000
VALID_SCALES = (1, 2, 4)
_ENHANCE_LOCK = threading.Lock()
# A running job whose page has not asked for progress this long is abandoned (hidden tabs poll once a minute)
ABANDONED_AFTER_SECONDS = 180.0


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
    warning: str = ""


def _apply_strength(ai: np.ndarray, plain: np.ndarray, strength: float, scale: int) -> None:
    """In place: `ai` becomes plain + strength*(ai-plain), with extra crispness above 0.8. Strip-wise."""
    blend = min(1.0, strength / 0.8)
    crisp = max(0.0, strength - 0.8) * 5.0  # 0 .. 1
    h = ai.shape[0]
    step = 384
    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        if blend < 0.999:
            a = ai[y0:y1].astype(np.float32)
            p = plain[y0:y1].astype(np.float32)
            ai[y0:y1] = np.clip(p + blend * (a - p) + 0.5, 0, 255).astype(np.uint8)
    if crisp > 0.01:
        prev_tail = None
        k = np.ones((2 * max(1, scale) + 1,) * 2, np.uint8)
        for y0 in range(0, h, step):
            y1 = min(h, y0 + step)
            top = min(16, y0)
            block = ai[y0 : min(h, y1 + 16)].copy()
            if top:
                block = np.concatenate([prev_tail[-top:], block], axis=0)
            prev_tail = ai[max(0, y1 - 16) : y1].copy()
            luma = cv2.cvtColor(block, cv2.COLOR_RGB2GRAY).astype(np.float32)
            detail = luma - cv2.GaussianBlur(luma, (0, 0), 0.6 * max(1, scale))
            sharp = np.clip(luma + 1.4 * crisp * detail, cv2.erode(luma, k), cv2.dilate(luma, k))
            delta = (sharp - luma)[top : top + (y1 - y0)]
            ai[y0:y1] = np.clip(ai[y0:y1].astype(np.float32) + delta[..., None] + 0.5, 0, 255).astype(np.uint8)


def _pre_shrink_factor(rgb: np.ndarray) -> float:
    """
    DAT2 removes blur of roughly one pixel. A photo that is blurrier than that (soft phone photo, enlarged
    thumbnail) came out of it almost unchanged. Shrinking it first makes the blur about one pixel wide again,
    so the model can rebuild real edges (shirt pattern, fur) and the result is enlarged back to the size asked.
    Measured on the SHARPEST parts of the photo (subject), so a sharp subject with a soft background (bokeh)
    is not shrunk. 1.0 = no shrinking.
    """
    from .auto_tune import subject_blur

    f = 1.0 - 0.6 * (subject_blur(rgb) - 0.05)
    # 0.7 at most: shrinking harder made fur and fabric look painted and lost small details (teeth)
    return 1.0 if f > 0.95 else float(np.clip(f, 0.7, 1.0))


BIG_FACE_EYES = 120  # eye distance (px) after shrinking above which the face is not redone
TILE_BUDGET = 400  # model runs per photo (~7 min on a small graphics card); bigger photos are shrunk first


def _budget_shrink(h: int, w: int, scale: int) -> float:
    """
    A big photo (phone photo, WhatsApp 1080x1920) needs over 1000 model runs and took 20-30 minutes. The model
    always enlarges 4x, so for 2x it has room to spare: the photo is shrunk until it fits the budget, never
    below what the model needs for the size asked (and never below half). Faces are redone from the original
    pixels afterwards. Photos within the budget are not touched.
    """
    n = upscaler.tile_count(h, w)
    if n <= TILE_BUDGET:
        return 1.0
    return float(max((TILE_BUDGET / n) ** 0.5, scale / 4.0, 0.5))


def estimate_seconds(rgb: np.ndarray, scale: int, faces: int = 0, eye_px: float = 0.0) -> int:
    """Rough time for the whole job, from the same shrink rules the job uses and the speed measured so far."""
    src_h, src_w = rgb.shape[:2]
    ratio = min(1.0, MAX_OUTPUT_SIDE / (max(src_w, src_h) * scale), (MAX_OUTPUT_PIXELS / (src_w * src_h * scale**2)) ** 0.5)
    h, w = max(1, int(src_h * ratio)), max(1, int(src_w * ratio))
    shrink = min(_pre_shrink_factor(rgb), _budget_shrink(h, w, scale))
    tiles = upscaler.tile_count(max(1, int(round(h * shrink))), max(1, int(round(w * shrink))))
    if shrink < 1.0 and faces and eye_px * ratio * shrink < BIG_FACE_EYES:
        d = eye_px * ratio
        box_w, box_h = int(2.9 * d + 2 * (0.6 * d + 12)), int(3.8 * d + 2 * (0.6 * d + 12))
        tiles += faces * upscaler.tile_count(min(h, box_h), min(w, box_w))
    seconds = 8.0 + tiles * upscaler.expected_sec_per_tile()  # 8 s: loading the model
    if faces:
        seconds += 15.0 + 6.0 * faces
    return int(round(seconds))


def _faces_without_shrink(rgb: np.ndarray, out: np.ndarray, scale: int, status, check, shrink: float = 0.0) -> int:
    """
    Pre-shrinking sharpens clothes and background but smears small face details (teeth, eyelashes). Faces are
    therefore enlarged a second time from the ORIGINAL pixels (only a box around each face, so it is quick)
    and blended into `out` in place with a soft oval edge. The face model then works on this face as before.
    """
    from .face_restore import detect_face_landmarks

    try:
        faces = detect_face_landmarks(rgb)
    except Exception:
        return 0
    h, w = rgb.shape[:2]
    done = 0
    for lm in faces:
        check()
        d = float(np.linalg.norm(lm[0] - lm[1]))
        if d < 6 or d * shrink >= BIG_FACE_EYES:
            continue  # a big face keeps plenty of detail after shrinking; redoing it would cost as much as the photo
        cx, cy = float(lm[:, 0].mean()), float(lm[:, 1].mean())
        ax, ay = 1.45 * d, 1.9 * d  # oval: forehead to chin, cheek to cheek
        pad = int(0.6 * d) + 12
        x0, x1 = max(0, int(cx - ax) - pad), min(w, int(cx + ax) + pad + 1)
        y0, y1 = max(0, int(cy - ay) - pad), min(h, int(cy + ay) + pad + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        status("Yüz bölgesi küçültmeden netleştiriliyor...")
        face_up = upscaler.upscale(np.ascontiguousarray(rgb[y0:y1, x0:x1]), scale, lambda _d, _n: None, status, check)
        m = np.zeros(face_up.shape[:2], np.float32)
        cv2.ellipse(m, (int((cx - x0) * scale), int((cy - y0 - 0.15 * d) * scale)),
                    (int(ax * scale), int(ay * scale)), 0, 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.35 * d * scale))[..., None]
        region = out[y0 * scale : y1 * scale, x0 * scale : x1 * scale]
        region[:] = np.clip(region * (1.0 - m) + face_up * m + 0.5, 0, 255).astype(np.uint8)
        done += 1
    return done


EXTRA_DETAIL_GAIN = 0.7  # "Ekstra AI": how much more of the detail the AI added is laid on top


def _extra_detail(ai: np.ndarray, plain: np.ndarray, scale: int) -> None:
    """
    In place, "Ekstra AI" for Netlik: strengthen exactly the detail the AI model produced (ai - plain), nothing
    else, so noise or JPEG blocks the model removed are not brought back. Each pixel stays inside the brightest
    and darkest value of its neighbourhood in the AI result, which prevents halos and white/black fringes.
    """
    h = ai.shape[0]
    step, margin = 384, 8
    k = np.ones((2 * max(1, scale // 2) + 1,) * 2, np.uint8)
    results = []
    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        a0, a1 = max(0, y0 - margin), min(h, y1 + margin)
        a = ai[a0:a1]
        lo, hi = cv2.erode(a, k).astype(np.float32), cv2.dilate(a, k).astype(np.float32)
        af = a.astype(np.float32)
        boosted = np.clip(af + EXTRA_DETAIL_GAIN * (af - plain[a0:a1].astype(np.float32)), lo, hi)
        results.append((y0, y1, np.clip(boosted[y0 - a0 : y0 - a0 + (y1 - y0)] + 0.5, 0, 255).astype(np.uint8)))
        if len(results) > 1:  # write back one strip behind, its rows are no longer read as context
            r0, r1, r = results.pop(0)
            ai[r0:r1] = r
    for r0, r1, r in results:
        ai[r0:r1] = r


def enhance_image_bytes(
    raw_bytes: bytes,
    scale: int = 2,
    sharpen: float = 0.8,
    face_strength: float = 0.8,
    output_format: str = "png",
    jpeg_quality: int = 92,
    job_id: str = "",
    extra: bool = False,
    target_size: tuple[int, int] = (0, 0),
) -> EnhanceResult:
    """Run the full pipeline. Safe to call from a worker thread; jobs are processed one at a time.
    `extra` ("Ekstra AI") strengthens the AI detail of the whole photo and runs the face model a second time.
    `target_size` (w, h): final size, e.g. the post format of a photo that came from Kırp at its real resolution."""
    return _enhance(raw_bytes, scale, sharpen, face_strength, output_format, jpeg_quality, job_id, bool(extra), target_size)


def _enhance(
    raw_bytes: bytes,
    scale: int,
    sharpen: float,
    face_strength: float,
    output_format: str,
    jpeg_quality: int,
    job_id: str,
    extra: bool,
    target_size: tuple[int, int] = (0, 0),
) -> EnhanceResult:
    t0 = time.perf_counter()
    if scale not in VALID_SCALES:
        raise ValueError("Ölçek 1, 2 veya 4 olmalıdır.")
    strength = float(np.clip(sharpen, 0.0, 1.0))
    face_v = float(np.clip(face_strength, 0.0, 1.0))
    prog = JobProgress(job_id)
    while not _ENHANCE_LOCK.acquire(timeout=0.25):
        prog.check_cancelled()
        job_registry.cancel_abandoned(job_id, ABANDONED_AFTER_SECONDS)
        prog.update(stage="Önceki işlem sürüyor, bitmesi bekleniyor (İptal edebilirsiniz)...")
    try:
        prog.update(status="running", pct=2, stage="Görsel çözümleniyor...")
        decoded = decode_image(raw_bytes)
        rgb, alpha = decoded.rgb, decoded.alpha
        src_h, src_w = rgb.shape[:2]

        # Keep the output within the supported size
        ratio = min(1.0, MAX_OUTPUT_SIDE / (max(src_w, src_h) * scale), (MAX_OUTPUT_PIXELS / (src_w * src_h * scale**2)) ** 0.5)
        if ratio < 1.0:
            rgb = resize_rgb_u8(rgb, max(1, int(src_w * ratio)), max(1, int(src_h * ratio)), method="area")
        h, w = rgb.shape[:2]
        out_w, out_h = w * scale, h * scale

        def status(text: str) -> None:
            prog.update(stage=text)

        def check() -> None:
            prog.check_cancelled()

        engine = "Büyütme (AI kapalı)"
        shrink = 1.0
        if strength > 0.005:
            started = time.perf_counter()

            first: list[float] = []  # [time, tiles] when the first tile was done (model warm-up excluded)
            prior = upscaler.expected_sec_per_tile()
            known = upscaler.speed_known()

            def progress(done: int, total: int) -> None:
                now = time.perf_counter()
                if not first:
                    first.extend((now, float(done)))
                n = done - first[1]
                measured = (now - first[0]) / n if n > 0 else prior
                # trust the speed measured on earlier photos at the start, the live speed more and more later
                w = min(1.0, n / 20.0) if known else (1.0 if n >= 5 else 0.0)
                left = (w * measured + (1.0 - w) * prior) * (total - done)
                if not known and n < 5:
                    eta = "süre ölçülüyor"  # new computer: no number until a few tiles were really timed
                else:
                    eta = f"~{int(left // 60)} dk {int(left % 60)} sn kaldı" if left >= 60 else f"~{int(left)} sn kaldı"
                prog.update(pct=5 + 80 * done / total, stage=f"Netleştiriliyor ({upscaler.device_name}) {done}/{total} · {eta}")

            status("Netleştirme modeli yükleniyor...")
            shrink = min(_pre_shrink_factor(rgb), _budget_shrink(h, w, scale))
            try:
                if shrink < 1.0:
                    # smallest model output (1x/2x/4x of the shrunk photo) that still covers the size asked
                    need = scale / shrink
                    k = next((c for c in VALID_SCALES if c >= need), 4)
                    small = resize_rgb_u8(rgb, max(1, int(round(w * shrink))), max(1, int(round(h * shrink))), method="area")
                    out = upscaler.upscale(small, k, progress, status, check)
                    del small
                    interp = cv2.INTER_AREA if out.shape[1] >= out_w else cv2.INTER_CUBIC
                    out = cv2.resize(out, (out_w, out_h), interpolation=interp)
                    _faces_without_shrink(rgb, out, scale, status, check, shrink)
                else:
                    out = upscaler.upscale(rgb, scale, progress, status, check)
                engine = f"DAT2 ({upscaler.last_device})"
            finally:
                upscaler.release()  # free memory for the face model
        else:
            out = None

        attempt = 0
        while True:
            check()
            try:
                plain = rgb.copy() if scale == 1 else cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
                if out is None:
                    out = plain
                else:
                    if strength != 0.8:
                        # after pre-shrinking the model already rebuilt the edges: less extra crispness on top,
                        # otherwise it starts to look painted
                        eff = strength if shrink >= 1.0 or strength <= 0.8 else 0.8 + 0.5 * (strength - 0.8)
                        _apply_strength(out, plain, eff, scale)
                    if extra:
                        _extra_detail(out, plain, scale)
                del plain
                break
            except Exception as exc:
                if not is_memory_error(exc):
                    raise
                attempt += 1
                wait_with_status(min(60, 10 * attempt), "Bellek yetersiz (netlik ayarı).", status, check)

        faces_count = 0
        warning = ""
        if face_v > 0.005 and face_restore.FACE_RESTORE_ENABLED and face_restore.detect_face_landmarks(out):
            prog.update(pct=86, stage="Yüzler belirginleştiriliyor...")
            if not face_restore.is_available() and not face_restore.ensure_model(status):
                raise RuntimeError(
                    "Yüz modeli hazırlanamadı (internet ya da bellek). Fotoğraf yarım bırakılmadı: "
                    "tekrar deneyin veya Yüz belirginleştirmeyi 0 yapın."
                )
            attempt = 0
            while True:
                check()
                work = out.copy()
                try:
                    faces_count = face_restore.restore_faces_inplace(work, strength=face_v, extra=extra)
                    out = work
                    break
                except Exception as exc:
                    if not is_memory_error(exc):
                        raise
                    face_restore.release_session()
                    attempt += 1
                    wait_with_status(min(60, 10 * attempt), "Bellek yetersiz (yüz).", status, check)
                finally:
                    face_restore.release_session()
            if faces_count:
                engine += " + RestoreFormer++"
        if extra and (strength > 0.005 or faces_count):
            engine += " + Ekstra AI"

        tw, th = (int(v) for v in target_size)
        if 16 <= tw <= MAX_OUTPUT_SIDE and 16 <= th <= MAX_OUTPUT_SIDE and (tw, th) != (out.shape[1], out.shape[0]):
            # the format size asked in Kırp: the AI enlarged the real pixels, now fit them to the post size
            interp = cv2.INTER_AREA if tw < out.shape[1] else cv2.INTER_CUBIC
            out = cv2.resize(out, (tw, th), interpolation=interp)

        final_alpha = None
        if alpha is not None:
            final_alpha = np.asarray(
                Image.fromarray(alpha, mode="L").resize((out.shape[1], out.shape[0]), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )

        check()
        prog.update(pct=95, stage="Görsel kodlanıyor...")
        out_bytes, media_type = encode_image(rgb=out, alpha=final_alpha, output_format=output_format, jpeg_quality=jpeg_quality)
        width, height = int(out.shape[1]), int(out.shape[0])
        del out, final_alpha
        prog.update(status="done", pct=100, stage="Tamamlandı.")
        return EnhanceResult(
            image_bytes=out_bytes,
            media_type=media_type,
            output_width=width,
            output_height=height,
            engine_used=engine,
            faces_protected=faces_count,
            process_ms=max(1, int(round((time.perf_counter() - t0) * 1000.0))),
            warning=warning,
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
