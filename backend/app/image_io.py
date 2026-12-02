"""Image decoding, EXIF orientation normalization, ICC -> sRGB conversion, and encoding."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Optional

import time
import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

try:
    from pillow_heif import register_heif_opener  # type: ignore

    register_heif_opener()
    HAS_HEIF = True
except ImportError:
    HAS_HEIF = False

# Safety guard against decompression bombs while supporting high-res DSLR/mobile photos
MAX_INPUT_PIXELS = 50_000_000
Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS


def _build_srgb_icc_bytes() -> Optional[bytes]:
    """Create canonical sRGB ICC profile bytes for consistent color rendering."""
    try:
        srgb_profile = ImageCms.createProfile("sRGB")
        return ImageCms.ImageCmsProfile(srgb_profile).tobytes()
    except Exception:
        return None


SRGB_ICC_BYTES: Optional[bytes] = _build_srgb_icc_bytes()


@dataclass
class DecodedImage:
    """Normalized sRGB image buffer with optional alpha channel."""

    rgb: np.ndarray  # uint8, shape (H, W, 3), strict RGB order
    alpha: Optional[np.ndarray]  # uint8, shape (H, W) or None
    width: int
    height: int
    had_icc: bool = False
    exif_transposed: bool = False


def _has_transparency(img: Image.Image) -> bool:
    if img.mode in ("RGBA", "LA", "PA"):
        return True
    if img.mode == "P" and "transparency" in img.info:
        return True
    return False


def _convert_pil_rgb_to_srgb(rgb_img: Image.Image, icc_bytes: Optional[bytes]) -> tuple[Image.Image, bool]:
    """Convert embedded ICC color space (e.g. Display P3 / AdobeRGB / CMYK) to sRGB safely."""
    if not icc_bytes:
        return rgb_img, False
    try:
        src_profile = ImageCms.ImageCmsProfile(BytesIO(icc_bytes))
        dst_profile = ImageCms.createProfile("sRGB")
        converted = ImageCms.profileToProfile(
            rgb_img,
            src_profile,
            dst_profile,
            renderingIntent=ImageCms.Intent.PERCEPTUAL,
            outputMode="RGB",
        )
        return converted if converted is not None else rgb_img, True
    except Exception:
        # Malformed or unsupported ICC profile: fall back gracefully without failing
        return rgb_img, False


def decode_image(raw_bytes: bytes) -> DecodedImage:
    """
    Decode raw image bytes into normalized sRGB uint8 numpy arrays.
    - Applies EXIF orientation immediately (`ImageOps.exif_transpose`) so pixel layout matches display
      and strips stale Orientation tags to prevent double-rotation downstream.
    - Converts embedded ICC profiles (Display P3, AdobeRGB, etc.) to sRGB.
    - Separates alpha channel cleanly if present.
    """
    if not raw_bytes:
        raise ValueError("Boş görsel verisi gönderildi.")

    try:
        img = Image.open(BytesIO(raw_bytes))
        img.load()
    except Image.DecompressionBombError as exc:
        raise ValueError("Görsel çözünürlüğü güvenlik sınırını aşıyor (maksimum 50 MP).") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError("Geçersiz veya bozuk görsel dosyası.") from exc

    width0, height0 = img.size
    if width0 < 1 or height0 < 1:
        raise ValueError("Görsel boyutları geçersiz.")
    if width0 * height0 > MAX_INPUT_PIXELS:
        raise ValueError("Görsel çözünürlüğü çok yüksek (maksimum 50 MP).")

    icc_bytes = img.info.get("icc_profile")

    # Detect EXIF orientation before transposing
    exif_orientation = 1
    try:
        exif_data = img.getexif()
        if exif_data:
            exif_orientation = int(exif_data.get(274, 1))  # 274 = Orientation tag
    except Exception:
        exif_orientation = 1

    # Apply EXIF orientation right away (also resets tag 274 on returned image)
    transposed = ImageOps.exif_transpose(img)
    if transposed is not None:
        img = transposed

    has_alpha = _has_transparency(img)
    alpha_np: Optional[np.ndarray] = None

    if has_alpha:
        rgba_img = img.convert("RGBA")
        r, g, b, a = rgba_img.split()
        alpha_arr = np.asarray(a, dtype=np.uint8)
        # Only keep alpha channel if there is actual non-opaque transparency
        if int(alpha_arr.min()) < 255:
            alpha_np = alpha_arr.copy()
        rgb_img = Image.merge("RGB", (r, g, b))
        rgb_img, converted_icc = _convert_pil_rgb_to_srgb(rgb_img, icc_bytes)
    elif img.mode == "CMYK" and icc_bytes:
        try:
            src_profile = ImageCms.ImageCmsProfile(BytesIO(icc_bytes))
            dst_profile = ImageCms.createProfile("sRGB")
            rgb_img = ImageCms.profileToProfile(img, src_profile, dst_profile, outputMode="RGB")
            converted_icc = True
        except Exception:
            rgb_img = img.convert("RGB")
            converted_icc = False
    else:
        rgb_img = img.convert("RGB")
        rgb_img, converted_icc = _convert_pil_rgb_to_srgb(rgb_img, icc_bytes)

    rgb_np = np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8))
    h, w = rgb_np.shape[:2]

    return DecodedImage(
        rgb=rgb_np,
        alpha=alpha_np,
        width=w,
        height=h,
        had_icc=converted_icc,
        exif_transposed=(exif_orientation != 1),
    )


def encode_image(
    rgb: np.ndarray,
    alpha: Optional[np.ndarray] = None,
    output_format: str = "png",
    jpeg_quality: int = 92,
) -> tuple[bytes, str]:
    """
    Encode sRGB uint8 array (and optional alpha) to PNG or JPEG bytes.
    - Embeds clean sRGB ICC profile and omits raw EXIF Orientation tags (zero double-rotation).
    - Uses 4:4:4 chroma subsampling (`subsampling=0`) for high-quality JPEGs (>= 90).
    """
    fmt = (output_format or "png").strip().lower()
    if fmt == "jpg":
        fmt = "jpeg"
    if fmt not in ("png", "jpeg"):
        raise ValueError("Desteklenmeyen çıktı formatı. 'png' veya 'jpeg' seçin.")

    quality = int(np.clip(jpeg_quality, 1, 100))
    rgb_u8 = np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8))

    buf = BytesIO()
    save_kwargs: dict = {}
    if SRGB_ICC_BYTES is not None:
        save_kwargs["icc_profile"] = SRGB_ICC_BYTES

    if fmt == "png":
        if alpha is not None:
            alpha_u8 = np.clip(alpha, 0, 255).astype(np.uint8)
            rgba_u8 = np.dstack([rgb_u8, alpha_u8])
            out_img = Image.fromarray(rgba_u8, mode="RGBA")
        else:
            out_img = Image.fromarray(rgb_u8, mode="RGB")
        out_img.save(buf, format="PNG", compress_level=6, **save_kwargs)
        return buf.getvalue(), "image/png"

    # JPEG does not support transparency -> composite cleanly over neutral white
    if alpha is not None:
        a_f = (np.clip(alpha, 0, 255).astype(np.float32) / 255.0)[..., None]
        composited = rgb_u8.astype(np.float32) * a_f + 255.0 * (1.0 - a_f)
        rgb_u8 = np.clip(np.rint(composited), 0, 255).astype(np.uint8)

    out_img = Image.fromarray(rgb_u8, mode="RGB")
    subsampling = 0 if quality >= 90 else 2  # 0 = 4:4:4 crisp chroma edges
    out_img.save(
        buf,
        format="JPEG",
        quality=quality,
        subsampling=subsampling,
        optimize=True,
        **save_kwargs,
    )
    return buf.getvalue(), "image/jpeg"


@dataclass
class ConvertedImageResult:
    image_bytes: bytes
    media_type: str
    output_width: int
    output_height: int
    process_ms: int


def convert_image_bytes(
    raw_bytes: bytes,
    output_format: str = "png",
    jpeg_quality: int = 95,
) -> ConvertedImageResult:
    """
    Decode any supported image (including Apple .HEIC / .HEIF with Display-P3 ICC & EXIF rotation)
    and re-encode cleanly to standard sRGB PNG or JPEG bytes.
    """
    t0 = time.perf_counter()
    decoded = decode_image(raw_bytes)
    img_bytes, media_type = encode_image(
        rgb=decoded.rgb,
        alpha=decoded.alpha,
        output_format=output_format,
        jpeg_quality=jpeg_quality,
    )
    elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))
    return ConvertedImageResult(
        image_bytes=img_bytes,
        media_type=media_type,
        output_width=decoded.width,
        output_height=decoded.height,
        process_ms=elapsed_ms,
    )
