"""Kapsamlı Backend API ve Doğal Görüntü İşleme Testleri (`test_api.py`).

Test kapsamı:
1. `GET /api/health` şema, çevrimdışı hazırlık ve CORS doğrulaması
2. `POST /api/smart-crop` portre yüz koruma (yüzü asla kesmeme) ve ana nesne saliency kadrajlama
3. `POST /api/enhance` 1x, 2x, 4x tam boyut doğruluğu, PNG/JPEG çıktıları ve özel HTTP başlıkları
4. Doğal görünüm kriterleri:
   - Yüksek kontrast kenarlarda beyaz/siyah halo (overshoot) ve aşırı kontrast/clipping olmaması
   - LAB renk gürültüsü temizliği + doğal luma dokusunun plastikleşmeden korunması
   - Portrede yüz algılama ve `face_protect=True` cilt koruma davranışı
   - `naturalness` parametresinin Lanczos4 doğal tabanıyla uyumu
   - EXIF Orientation (etiket 274) düzeltmesi, çift döndürme olmaması ve RGBA şeffaflık korunumu
   - Tile birleşim yerlerinde dikiş izi (seam) olmaması
"""

from __future__ import annotations

import asyncio
import sys
import threading
from io import BytesIO
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest
from PIL import Image, ImageDraw

# Ensure `backend/` is importable regardless of pytest rootdir
BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.main import EXPOSED_HEADERS, HAS_FASTAPI, app, create_aiohttp_app  # noqa: E402


class LiveHTTPTestClient:
    """Unified HTTP test client supporting FastAPI TestClient or live ephemeral aiohttp server."""

    def __init__(self) -> None:
        self._mode = "aiohttp"
        self._tc = None
        self._loop = None
        self._thread = None
        self._runner = None
        self.base_url = ""

        if HAS_FASTAPI:
            try:
                from fastapi.testclient import TestClient  # type: ignore

                self._tc = TestClient(app)
                self._mode = "fastapi"
                return
            except Exception:
                pass

        # Start real aiohttp server on ephemeral localhost port
        import requests
        from aiohttp import web

        self._requests = requests.Session()
        ready = threading.Event()
        port_holder: list[int] = []

        def _run_loop() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            aio_app = create_aiohttp_app()
            runner = web.AppRunner(aio_app)
            loop.run_until_complete(runner.setup())
            site = web.TCPSite(runner, "127.0.0.1", 0)
            loop.run_until_complete(site.start())
            self._runner = runner
            sockets = site._server.sockets  # type: ignore[attr-defined]
            port_holder.append(int(sockets[0].getsockname()[1]))
            ready.set()
            loop.run_forever()
            loop.run_until_complete(runner.cleanup())
            loop.close()

        self._thread = threading.Thread(target=_run_loop, daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)
        self.base_url = f"http://127.0.0.1:{port_holder[0]}"

    def get(self, path: str, headers: dict | None = None):
        if self._mode == "fastapi":
            return self._tc.get(path, headers=headers)
        return self._requests.get(self.base_url + path, headers=headers, timeout=15)

    def options(self, path: str, headers: dict | None = None):
        if self._mode == "fastapi":
            return self._tc.options(path, headers=headers)
        return self._requests.options(self.base_url + path, headers=headers, timeout=10)

    def post(
        self,
        path: str,
        data: dict | None = None,
        files: dict | None = None,
        headers: dict | None = None,
        json: dict | None = None,
    ):
        if self._mode == "fastapi":
            if json is not None:
                return self._tc.post(path, json=json, headers=headers)
            return self._tc.post(path, data=data, files=files, headers=headers)
        if json is not None:
            return self._requests.post(self.base_url + path, json=json, headers=headers, timeout=300)
        # Convert scalar values to str for requests multipart form encoding
        str_data = {k: str(v) for k, v in (data or {}).items()}
        return self._requests.post(self.base_url + path, data=str_data, files=files, headers=headers, timeout=300)

    def close(self) -> None:
        if self._mode == "fastapi" and self._tc is not None:
            self._tc.close()
        elif self._loop is not None:
            self._requests.close()
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=3.0)


@pytest.fixture(scope="module")
def client() -> Iterator[LiveHTTPTestClient]:
    c = LiveHTTPTestClient()
    yield c
    c.close()


# ---------------------------------------------------------------------------
# Realistic Synthetic Test Image Builders
# ---------------------------------------------------------------------------


def _encode_png(arr: np.ndarray, mode: str = "RGB") -> bytes:
    buf = BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def make_portrait_image(
    width: int = 480,
    height: int = 320,
    face_cx: int = 355,
    face_cy: int = 145,
    face_rx: int = 58,
    face_ry: int = 74,
    seed: int = 42,
) -> tuple[bytes, tuple[int, int, int, int]]:
    """
    Generate a shaded realistic-proportioned portrait with natural skin chromaticity,
    hair, eyebrows, eyes (sclera/iris/pupil), shaded nose bridge, lips, shoulders, and sensor grain.
    Returns `(png_bytes, expected_face_bbox_xywh)`.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Cool slate-blue studio backdrop (distinct from warm skin)
    bg_grad = 0.75 + 0.25 * (1.0 - yy / float(height))
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[..., 0] = 48.0 * bg_grad
    img[..., 1] = 64.0 * bg_grad
    img[..., 2] = 86.0 * bg_grad

    # Dark jacket / shoulders below head
    sh_dx = (xx - face_cx) / (face_rx * 2.1)
    sh_dy = (yy - (face_cy + face_ry * 1.65)) / (face_ry * 1.1)
    shoulders = (sh_dx**2 + sh_dy**2) <= 1.0
    img[shoulders] = [34.0, 38.0, 46.0]

    # Hair crown behind upper head
    hr_dx = (xx - face_cx) / (face_rx * 1.16)
    hr_dy = (yy - (face_cy - face_ry * 0.14)) / (face_ry * 1.12)
    hair_back = (hr_dx**2 + hr_dy**2) <= 1.0
    img[hair_back] = [38.0, 28.0, 22.0]

    # Neck
    neck_mask = (np.abs(xx - face_cx) < face_rx * 0.42) & (yy > face_cy + face_ry * 0.65) & (yy < face_cy + face_ry * 1.35)
    img[neck_mask] = [196.0, 148.0, 122.0]

    # 3D-shaded skin ellipsoid (natural warm skin tone: R~218, G~168, B~140 -> Cr~156, Cb~105)
    dx = (xx - face_cx) / float(face_rx)
    dy = (yy - face_cy) / float(face_ry)
    r2 = dx * dx + dy * dy
    head_mask = r2 <= 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
    # Soft studio key light from upper-front
    shade = 0.76 + 0.26 * np.clip(0.15 * (-dx) + 0.20 * (-dy) + 0.92 * nz, 0.0, 1.0)
    skin_r = 222.0 * shade
    skin_g = 171.0 * shade
    skin_b = 142.0 * shade

    # Bright nasal bridge highlight between eyes
    bridge = np.exp(-(((xx - face_cx) / (face_rx * 0.13)) ** 2 + ((yy - (face_cy + face_ry * 0.02)) / (face_ry * 0.28)) ** 2))
    skin_r += 14.0 * bridge
    skin_g += 12.0 * bridge
    skin_b += 10.0 * bridge

    img[..., 0] = np.where(head_mask, skin_r, img[..., 0])
    img[..., 1] = np.where(head_mask, skin_g, img[..., 1])
    img[..., 2] = np.where(head_mask, skin_b, img[..., 2])

    # Forehead hairline cap
    hair_top = head_mask & (yy < face_cy - face_ry * (0.58 + 0.18 * (dx * dx)))
    img[hair_top] = [36.0, 26.0, 20.0]

    # Eyebrows & Eyes (key Viola-Jones / Haar dark eye-socket features)
    for side in (-1.0, 1.0):
        ex = face_cx + side * face_rx * 0.36
        ey = face_cy - face_ry * 0.10

        # Subtle eye-socket shadow
        sock = np.exp(-(((xx - ex) / (face_rx * 0.24)) ** 2 + ((yy - ey) / (face_ry * 0.16)) ** 2))
        for c in range(3):
            img[..., c] = np.where(head_mask, img[..., c] * (1.0 - 0.24 * sock), img[..., c])

        # Eyebrow arch
        brow_y = ey - face_ry * 0.16 + 0.03 * face_ry * (((xx - ex) / (face_rx * 0.22)) ** 2)
        brow = (np.abs(xx - ex) < face_rx * 0.23) & (np.abs(yy - brow_y) < max(2.0, face_ry * 0.045))
        img[brow] = [42.0, 30.0, 24.0]

        # Sclera
        eye_open = (((xx - ex) / (face_rx * 0.17)) ** 2 + ((yy - ey) / (face_ry * 0.085)) ** 2) <= 1.0
        img[eye_open] = [232.0, 230.0, 228.0]

        # Dark iris & pupil + upper lash line
        iris = (((xx - ex) / (face_rx * 0.095)) ** 2 + ((yy - ey) / (face_ry * 0.08)) ** 2) <= 1.0
        img[iris] = [52.0, 38.0, 28.0]
        pupil = (((xx - ex) / (face_rx * 0.045)) ** 2 + ((yy - ey) / (face_ry * 0.045)) ** 2) <= 1.0
        img[pupil] = [18.0, 16.0, 16.0]
        lash = (np.abs(xx - ex) < face_rx * 0.18) & (np.abs(yy - (ey - face_ry * 0.075)) < 1.8)
        img[lash] = [22.0, 18.0, 18.0]

    # Nose base shadow (nostrils)
    nostril = (np.abs(xx - face_cx) < face_rx * 0.16) & (np.abs(yy - (face_cy + face_ry * 0.24)) < max(2.0, face_ry * 0.04))
    img[nostril] = [138.0, 96.0, 78.0]

    # Lips
    mouth_y = face_cy + face_ry * 0.48
    lips = (((xx - face_cx) / (face_rx * 0.28)) ** 2 + ((yy - mouth_y) / (face_ry * 0.085)) ** 2) <= 1.0
    img[lips] = [168.0, 92.0, 90.0]
    mouth_line = (np.abs(xx - face_cx) < face_rx * 0.24) & (np.abs(yy - mouth_y) < 1.3)
    img[mouth_line] = [95.0, 48.0, 48.0]

    # Add realistic fine photographic grain + mild chroma sensor noise
    luma_grain = rng.normal(0.0, 2.2, size=(height, width, 1)).astype(np.float32)
    chroma_noise = rng.normal(0.0, 3.0, size=(height, width, 3)).astype(np.float32)
    img_u8 = np.clip(np.rint(img + luma_grain + chroma_noise), 0, 255).astype(np.uint8)

    bbox = (
        max(0, face_cx - face_rx),
        max(0, face_cy - face_ry),
        min(width, 2 * face_rx),
        min(height, 2 * face_ry),
    )
    return _encode_png(img_u8), bbox


def make_salient_object_image(width: int = 500, height: int = 340) -> tuple[bytes, tuple[int, int, int, int]]:
    """Create a scene with a crisp colorful product object on the left against a soft neutral background."""
    img = np.full((height, width, 3), [228, 230, 233], dtype=np.uint8)
    pil = Image.fromarray(img, mode="RGB")
    draw = ImageDraw.Draw(pil)

    # Main object situated in x=[55..175], y=[95..245]
    obj_box = (55, 95, 120, 150)  # x, y, w, h
    x0, y0, ow, oh = obj_box
    draw.rounded_rectangle([x0, y0, x0 + ow, y0 + oh], radius=16, fill=(215, 58, 42), outline=(30, 30, 35), width=4)
    # Crisp internal geometric details on the product
    for row in range(y0 + 20, y0 + oh - 20, 18):
        draw.line([(x0 + 16, row), (x0 + ow - 16, row)], fill=(250, 235, 190), width=3)
    draw.ellipse([x0 + 35, y0 + 45, x0 + 85, y0 + 95], fill=(28, 95, 185), outline=(255, 255, 255), width=3)

    buf = BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue(), obj_box


def make_step_edge_and_noise_image(width: int = 160, height: int = 120, seed: int = 7) -> bytes:
    """
    Build test chart with:
    - High-contrast vertical step edge (dark gray 42 | bright gray 212, well inside [0, 255] to measure halos/clipping)
    - Diagonal fine line & checkerboard texture
    - Controlled chroma noise patch
    """
    rng = np.random.default_rng(seed)
    arr = np.zeros((height, width, 3), dtype=np.float32)
    mid = width // 2
    arr[:, :mid, :] = 42.0
    arr[:, mid:, :] = 212.0

    # Subtle diagonal gray bar in lower half (within safe dynamic range [65..185])
    yy, xx = np.mgrid[0:height, 0:width]
    diag = (yy > height // 2) & (np.abs((xx - mid) - (yy - height * 3 // 4)) < 5)
    arr[diag] = 128.0

    # Add moderate chroma noise on left quadrant (away from edge) to verify LAB chroma denoising
    noise = rng.normal(0.0, 5.5, size=(height // 2, mid - 12, 3)).astype(np.float32)
    noise -= noise.mean(axis=-1, keepdims=True)  # pure zero-luma chroma noise
    arr[: height // 2, : mid - 12, :] += noise

    u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return _encode_png(u8)


# ---------------------------------------------------------------------------
# 1. Health & CORS Contract Tests
# ---------------------------------------------------------------------------


def test_health_endpoint_and_cors(client: LiveHTTPTestClient) -> None:
    resp = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert isinstance(data["engine"], str) and len(data["engine"]) > 0
    assert isinstance(data["models_loaded"], list) and len(data["models_loaded"]) >= 1
    assert data["offline_ready"] is True

    # Preflight CORS verification
    opt = client.options(
        "/api/enhance",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert opt.status_code in (200, 204)
    allow_origin = opt.headers.get("Access-Control-Allow-Origin", "")
    assert allow_origin in ("*", "http://localhost:5173")


# ---------------------------------------------------------------------------
# 2. Smart Crop Tests (Face Preservation & Salient Object Framing)
# ---------------------------------------------------------------------------


def test_smart_crop_preserves_off_center_portrait_face(client: LiveHTTPTestClient) -> None:
    # Portrait situated on the right side (x ~ 297..413) of a 480x320 landscape frame
    png_bytes, (fx, fy, fw, fh) = make_portrait_image(
        width=480, height=320, face_cx=355, face_cy=145, face_rx=58, face_ry=74
    )

    # Request 4:5 Instagram portrait crop (target 1080x1350 -> crop width = 320 * 0.8 = 256px, height = 320px)
    resp = client.post(
        "/api/smart-crop",
        data={"target_width": 1080, "target_height": 1350},
        files={"file": ("portrait.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["source_size"] == {"width": 480, "height": 320}
    assert body["faces_detected"] >= 1

    crop = body["crop"]
    assert crop["width"] == 256
    assert crop["height"] == 320
    assert 0 <= crop["x"] <= 480 - 256
    assert crop["y"] == 0

    # CRITICAL: Face bounding box must NOT be sliced by the crop window!
    assert crop["x"] <= fx, f"Crop x={crop['x']} sliced left side of face fx={fx}"
    assert crop["x"] + crop["width"] >= fx + fw, (
        f"Crop right={crop['x'] + crop['width']} sliced right side of face {fx + fw}"
    )

    fp = body["focus_point"]
    assert 0.55 <= fp["x"] <= 0.95
    assert 0.15 <= fp["y"] <= 0.75


def test_smart_crop_preserves_salient_non_face_object(client: LiveHTTPTestClient) -> None:
    png_bytes, (ox, oy, ow, oh) = make_salient_object_image(width=500, height=340)

    # Request 1:1 square crop (340x340 out of 500x340)
    resp = client.post(
        "/api/smart-crop",
        data={"target_width": 1080, "target_height": 1080},
        files={"file": ("product.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()

    crop = body["crop"]
    assert crop["width"] == 340
    assert crop["height"] == 340

    # Main object at x=[55..175] must be completely contained inside crop
    assert crop["x"] <= ox
    assert crop["x"] + crop["width"] >= ox + ow
    assert body["focus_point"]["x"] < 0.50


def test_smart_crop_invalid_dimensions_rejected(client: LiveHTTPTestClient) -> None:
    png_bytes, _ = make_salient_object_image(120, 120)
    resp = client.post(
        "/api/smart-crop",
        data={"target_width": 0, "target_height": 1080},
        files={"file": ("img.png", png_bytes, "image/png")},
    )
    assert resp.status_code in (400, 422)


# ---------------------------------------------------------------------------
# 3. Enhance Endpoint Tests (1x, 2x, 4x, Formats, Headers, Zero Halos/Plastic)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_enhance_exact_dimensions_and_headers(client: LiveHTTPTestClient, scale: int) -> None:
    src_w, src_h = 96, 72
    png_bytes = make_step_edge_and_noise_image(width=src_w, height=src_h)

    resp = client.post(
        "/api/enhance",
        data={
            "scale": scale,
            "mode": "natural",
            "denoise": 0.40,
            "sharpen": 0.35,
            "naturalness": 0.75,
            "face_protect": "true",
            "output_format": "png",
        },
        files={"file": ("chart.png", png_bytes, "image/png")},
        headers={"Origin": "http://localhost:5173"},
    )
    assert resp.status_code == 200
    assert resp.headers["Content-Type"].startswith("image/png")

    # Verify all required custom headers + CORS exposed headers
    exposed = resp.headers.get("Access-Control-Expose-Headers", "")
    exposed_lower = {h.strip().lower() for h in exposed.split(",") if h.strip()}
    for required_hdr in EXPOSED_HEADERS:
        assert required_hdr in resp.headers, f"Missing header {required_hdr}"
        assert required_hdr.lower() in exposed_lower, f"Header {required_hdr} not exposed in CORS"

    exp_w, exp_h = src_w * scale, src_h * scale
    assert int(resp.headers["X-Output-Width"]) == exp_w
    assert int(resp.headers["X-Output-Height"]) == exp_h
    assert int(resp.headers["X-Process-Ms"]) >= 1

    out_img = Image.open(BytesIO(resp.content))
    assert out_img.size == (exp_w, exp_h)


def test_enhance_jpeg_output_and_no_halo_or_clipping(client: LiveHTTPTestClient) -> None:
    src_w, src_h = 160, 120
    png_bytes = make_step_edge_and_noise_image(width=src_w, height=src_h)

    # Test strong sharpening in "detail" mode to prove overshoot-clamping prevents white/black halos!
    resp_png = client.post(
        "/api/enhance",
        data={
            "scale": 2,
            "mode": "detail",
            "denoise": 0.55,
            "sharpen": 0.85,
            "naturalness": 0.65,
            "face_protect": "false",
            "output_format": "png",
        },
        files={"file": ("edge.png", png_bytes, "image/png")},
    )
    assert resp_png.status_code == 200
    enh_arr = np.asarray(Image.open(BytesIO(resp_png.content)).convert("RGB"), dtype=np.float32)

    # Original step edge was 42 | 212. Check top half around the vertical edge -> zero extreme ringing/clipping!
    top_half = enh_arr[: src_h, :, :]
    clipped_black = float(np.mean(top_half <= 1.0))
    clipped_white = float(np.mean(top_half >= 254.0))
    assert clipped_black == 0.0, f"Unexpected shadow clipping near step edge: {clipped_black}"
    assert clipped_white == 0.0, f"Unexpected highlight halo clipping near step edge: {clipped_white}"
    assert float(top_half.max()) <= 224.0, f"Bright halo overshoot too high: {top_half.max()}"
    assert float(top_half.min()) >= 30.0, f"Dark halo undershoot too low: {top_half.min()}"

    # Also verify JPEG format output with quality=93
    resp_jpg = client.post(
        "/api/enhance",
        data={
            "scale": 2,
            "mode": "natural",
            "output_format": "jpeg",
            "jpeg_quality": 93,
        },
        files={"file": ("edge.png", png_bytes, "image/png")},
    )
    assert resp_jpg.status_code == 200
    assert resp_jpg.headers["Content-Type"].startswith("image/jpeg")
    jpg_img = Image.open(BytesIO(resp_jpg.content))
    assert jpg_img.format == "JPEG"
    assert jpg_img.size == (src_w * 2, src_h * 2)


def test_enhance_portrait_face_protection_and_non_plastic_skin(client: LiveHTTPTestClient, monkeypatch) -> None:
    # This test covers the sharpening/skin-protection pipeline; the separate GFPGAN face step is tested elsewhere.
    import app.face_restore as _fr

    monkeypatch.setattr(_fr, "FACE_RESTORE_ENABLED", False)
    png_bytes, (fx, fy, fw, fh) = make_portrait_image(
        width=280, height=240, face_cx=140, face_cy=115, face_rx=48, face_ry=62
    )
    orig_arr = np.asarray(Image.open(BytesIO(png_bytes)).convert("RGB"), dtype=np.float32)

    resp_prot = client.post(
        "/api/enhance",
        data={
            "scale": 1,
            "mode": "portrait",
            "denoise": 0.45,
            "sharpen": 0.80,
            "naturalness": 0.75,
            "face_protect": "true",
            "output_format": "png",
        },
        files={"file": ("portrait.png", png_bytes, "image/png")},
    )
    assert resp_prot.status_code == 200
    assert int(resp_prot.headers["X-Faces-Protected"]) >= 1

    prot_arr = np.asarray(Image.open(BytesIO(resp_prot.content)).convert("RGB"), dtype=np.float32)

    # Compare against face_protect=False with low naturalness
    resp_unprot = client.post(
        "/api/enhance",
        data={
            "scale": 1,
            "mode": "detail",
            "denoise": 0.10,
            "sharpen": 0.85,
            "naturalness": 0.10,
            "face_protect": "false",
            "output_format": "png",
        },
        files={"file": ("portrait.png", png_bytes, "image/png")},
    )
    unprot_arr = np.asarray(Image.open(BytesIO(resp_unprot.content)).convert("RGB"), dtype=np.float32)

    # Sample smooth cheek patch inside face
    cheek_slice = (slice(122, 146), slice(105, 128))
    orig_cheek_std = float(np.std(orig_arr[cheek_slice]))
    prot_cheek_std = float(np.std(prot_arr[cheek_slice]))
    unprot_cheek_std = float(np.std(unprot_arr[cheek_slice]))

    # 1) Protected skin does NOT amplify crunchy pore/noise contrast like unprotected detail sharpening
    assert prot_cheek_std < unprot_cheek_std
    # 2) Protected skin is NOT wiped into flat zero-variance plastic wax (retains organic micro-variation)
    assert prot_cheek_std > 0.25 * orig_cheek_std


def test_exif_transpose_and_rgba_alpha_preservation(client: LiveHTTPTestClient) -> None:
    # 1. EXIF Orientation = 6 (stored 80x120, displayed 120x80 after 90° CW transpose)
    raw_stored = np.zeros((120, 80, 3), dtype=np.uint8)
    raw_stored[:30, :, 0] = 220  # Red band on stored top -> moves to right after 90° CW
    pil_exif = Image.fromarray(raw_stored, mode="RGB")
    exif = pil_exif.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    exif_buf = BytesIO()
    pil_exif.save(exif_buf, format="JPEG", exif=exif.tobytes(), quality=95)

    resp_exif = client.post(
        "/api/enhance",
        data={"scale": 2, "output_format": "jpeg"},
        files={"file": ("rotated.jpg", exif_buf.getvalue(), "image/jpeg")},
    )
    assert resp_exif.status_code == 200
    # Transposed input is 120x80 -> 2x output MUST be 240x160, with NO stale Orientation tag!
    assert int(resp_exif.headers["X-Output-Width"]) == 240
    assert int(resp_exif.headers["X-Output-Height"]) == 160
    out_exif_img = Image.open(BytesIO(resp_exif.content))
    assert out_exif_img.size == (240, 160)
    assert out_exif_img.getexif().get(274, 1) == 1

    # 2. RGBA Transparency Preservation on PNG & Clean White Composite on JPEG
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[..., :3] = [40, 140, 220]
    rgba[:, :32, 3] = 0  # Left half fully transparent
    rgba[:, 32:, 3] = 255  # Right half opaque
    rgba_bytes = _encode_png(rgba, mode="RGBA")

    resp_rgba_png = client.post(
        "/api/enhance",
        data={"scale": 2, "output_format": "png"},
        files={"file": ("badge.png", rgba_bytes, "image/png")},
    )
    assert resp_rgba_png.status_code == 200
    out_rgba = Image.open(BytesIO(resp_rgba_png.content))
    assert out_rgba.mode == "RGBA"
    assert out_rgba.size == (128, 128)
    out_alpha = np.asarray(out_rgba)[..., 3]
    assert int(out_alpha[:, :20].max()) == 0
    assert int(out_alpha[:, -20:].min()) == 255

    resp_rgba_jpg = client.post(
        "/api/enhance",
        data={"scale": 1, "output_format": "jpeg"},
        files={"file": ("badge.png", rgba_bytes, "image/png")},
    )
    assert resp_rgba_jpg.status_code == 200
    out_jpg_rgb = np.asarray(Image.open(BytesIO(resp_rgba_jpg.content)).convert("RGB"))
    # Transparent left side must composite to clean white (~255), NOT black (0)!
    assert float(out_jpg_rgb[:, :20].mean()) > 248.0


def test_tiled_upscale_has_zero_seam_discontinuity(client: LiveHTTPTestClient) -> None:
    # 320x300 exceeds 256x256 tile size, exercising overlap feather blending at x=256
    w, h = 320, 300
    xx = np.linspace(40.0, 210.0, w, dtype=np.float32)[None, :]
    yy = np.linspace(50.0, 190.0, h, dtype=np.float32)[:, None]
    grad_img = np.dstack([xx + 0.0 * yy, 0.5 * (xx + yy), yy + 0.0 * xx])
    png_bytes = _encode_png(np.clip(np.rint(grad_img), 0, 255).astype(np.uint8))

    resp = client.post(
        "/api/enhance",
        data={"scale": 2, "mode": "natural", "sharpen": 0.4, "output_format": "png"},
        files={"file": ("smooth_large.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    out = np.asarray(Image.open(BytesIO(resp.content)).convert("RGB"), dtype=np.float32)
    assert out.shape == (600, 640, 3)

    # Verify zero vertical/horizontal tile seam (column/row profile steps stay within 1-LSB quantization)
    col_profile_step = float(np.abs(np.diff(out.mean(axis=0), axis=0)).max())
    row_profile_step = float(np.abs(np.diff(out.mean(axis=1), axis=0)).max())
    assert col_profile_step < 2.0, f"Detected vertical tile seam jump: {col_profile_step}"
    assert row_profile_step < 2.0, f"Detected horizontal tile seam jump: {row_profile_step}"

    # Single-pixel step including natural micro-grain dither must also remain tiny
    col_diffs = np.abs(np.diff(out, axis=1))
    assert float(col_diffs.max()) <= 3.5, f"Detected abrupt pixel jump: {col_diffs.max()}"


def test_naturalness_curve_and_lab_chroma_denoise(client: LiveHTTPTestClient) -> None:
    png_bytes = make_step_edge_and_noise_image(width=140, height=100, seed=99)
    orig_rgb = np.asarray(Image.open(BytesIO(png_bytes)).convert("RGB"), dtype=np.float32)

    # 1. Verify LAB chroma denoising suppresses zero-luma color blotches in top-left quadrant
    resp_dn = client.post(
        "/api/enhance",
        data={"scale": 1, "mode": "natural", "denoise": 0.75, "sharpen": 0.15, "naturalness": 0.70},
        files={"file": ("noisy.png", png_bytes, "image/png")},
    )
    assert resp_dn.status_code == 200
    dn_rgb = np.asarray(Image.open(BytesIO(resp_dn.content)).convert("RGB"), dtype=np.float32)

    patch_orig = orig_rgb[6:44, 6:52, :]
    patch_dn = dn_rgb[6:44, 6:52, :]
    orig_rg_diff_std = float(np.std(patch_orig[..., 0] - patch_orig[..., 1]))
    dn_rg_diff_std = float(np.std(patch_dn[..., 0] - patch_dn[..., 1]))
    assert dn_rg_diff_std < 0.65 * orig_rg_diff_std, "Expected strong chroma noise suppression"

    # 2. Verify higher `naturalness` keeps image closer to clean baseline than aggressive `naturalness=0.0`
    resp_low_nat = client.post(
        "/api/enhance",
        data={"scale": 1, "mode": "detail", "denoise": 0.2, "sharpen": 0.85, "naturalness": 0.05},
        files={"file": ("noisy.png", png_bytes, "image/png")},
    )
    resp_high_nat = client.post(
        "/api/enhance",
        data={"scale": 1, "mode": "detail", "denoise": 0.2, "sharpen": 0.85, "naturalness": 0.95},
        files={"file": ("noisy.png", png_bytes, "image/png")},
    )
    low_nat_rgb = np.asarray(Image.open(BytesIO(resp_low_nat.content)).convert("RGB"), dtype=np.float32)
    high_nat_rgb = np.asarray(Image.open(BytesIO(resp_high_nat.content)).convert("RGB"), dtype=np.float32)

    diff_low_nat = float(np.mean(np.abs(low_nat_rgb - dn_rgb)))
    diff_high_nat = float(np.mean(np.abs(high_nat_rgb - dn_rgb)))
    assert diff_high_nat < diff_low_nat


def test_icc_srgb_preservation_and_invalid_inputs(client: LiveHTTPTestClient) -> None:
    from PIL import ImageCms

    # Image with explicit embedded ICC profile
    arr = np.full((48, 48, 3), [180, 95, 60], dtype=np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    buf = BytesIO()
    pil.save(buf, format="PNG", icc_profile=icc)

    resp = client.post(
        "/api/enhance",
        data={"scale": 1, "output_format": "png"},
        files={"file": ("icc.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 200
    out_pil = Image.open(BytesIO(resp.content))
    assert out_pil.info.get("icc_profile") is not None

    # Invalid scale (e.g. 3x) -> 400
    resp_bad_scale = client.post(
        "/api/enhance",
        data={"scale": 3},
        files={"file": ("icc.png", buf.getvalue(), "image/png")},
    )
    assert resp_bad_scale.status_code in (400, 422)

    # Corrupt binary upload -> 400
    resp_corrupt = client.post(
        "/api/enhance",
        data={"scale": 2},
        files={"file": ("broken.png", b"not-a-valid-image-binary", "image/png")},
    )
    assert resp_corrupt.status_code in (400, 422)


def test_onnx_superres_sessions_and_opencv_engine_active(client: LiveHTTPTestClient) -> None:
    """Verify real FastAPI + OpenCV 5.x + Real-ESRGAN v3 ONNX sessions are loaded and dramatically sharper than Lanczos."""
    import onnxruntime as ort
    from app.model_manager import ONNXSuperResManager
    from app.vision_ops import sobel_gradient_magnitude

    mgr = ONNXSuperResManager()
    s2 = mgr.get_session_for_scale(2)
    s4 = mgr.get_session_for_scale(4)
    assert s2 is not None and "realesr" in s2[0]
    assert isinstance(s2[1], ort.InferenceSession)
    assert s4 is not None and "realesr" in s4[0]
    assert isinstance(s4[1], ort.InferenceSession)

    health = client.get("/api/health").json()
    assert health["engine"] == "onnx-tiled+opencv-hybrid"
    assert "realesr-general-x4v3.onnx" in health["models_loaded"]

    # Create a blurry JPEG-compressed 96x72 architectural/sunset-like frame and verify 4x Real-ESRGAN
    # produces substantially stronger crisp edge gradients than plain 4x Lanczos!
    hi_arr = np.zeros((288, 384, 3), dtype=np.uint8)
    hi_arr[:, :] = [235, 195, 145]  # warm sunset sky
    hi_arr[80:240, 110:190] = [95, 68, 52]  # warm stone tower
    hi_arr[95:225:24, 125:175:18] = [30, 24, 22]  # crisp tower windows
    hi_pil = Image.fromarray(hi_arr, mode="RGB")
    low_pil = hi_pil.resize((96, 72), resample=Image.Resampling.BILINEAR)
    jpeg_buf = BytesIO()
    low_pil.save(jpeg_buf, format="JPEG", quality=55)
    blurry_jpeg = jpeg_buf.getvalue()

    lanczos_4x = np.asarray(
        Image.open(BytesIO(blurry_jpeg)).convert("RGB").resize((384, 288), resample=Image.Resampling.LANCZOS),
        dtype=np.float32,
    )

    resp = client.post(
        "/api/enhance",
        data={"scale": 4, "mode": "detail", "sharpen": 0.72, "naturalness": 0.25, "output_format": "png"},
        files={"file": ("sunset_tower.jpg", blurry_jpeg, "image/jpeg")},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Engine-Used"] == "onnx-tiled:realesr-general-x4v3.onnx"
    sr_4x = np.asarray(Image.open(BytesIO(resp.content)).convert("RGB"), dtype=np.float32)
    assert sr_4x.shape == (288, 384, 3)

    # Measure acutance only on the true structural edges of the ground-truth frame (flat sky/wall regions,
    # where Real-ESRGAN correctly removes JPEG noise, would otherwise dilute a whole-frame gradient mean).
    gt_grad = sobel_gradient_magnitude(hi_arr.astype(np.float32).mean(axis=2))
    edge_mask = gt_grad > np.percentile(gt_grad, 90)
    grad_lanc = float(np.mean(sobel_gradient_magnitude(lanczos_4x.mean(axis=2))[edge_mask]))
    grad_sr = float(np.mean(sobel_gradient_magnitude(sr_4x.mean(axis=2))[edge_mask]))
    assert grad_sr > grad_lanc * 1.25, f"Expected Real-ESRGAN sharpness ({grad_sr:.2f}) >> Lanczos ({grad_lanc:.2f})"

    # Fidelity: the reconstruction must also be closer to the ground truth than plain Lanczos.
    def _mse(a: np.ndarray) -> float:
        return float(np.mean((a - hi_arr.astype(np.float32)) ** 2))

    assert _mse(sr_4x) < _mse(lanczos_4x)


def test_high_res_memory_safe_2x_and_4x_enhance(client: LiveHTTPTestClient) -> None:
    """
    Verify full-sized 960x720 -> 2x (1920x1440) and 800x600 -> 4x (3200x2400) enhancements
    complete fast and without ArrayMemoryError / Windows commit-limit exhaustion.
    """
    # 1) 960x720 -> 2x (1920x1440) portrait-like photo
    png_960, _ = make_portrait_image(
        width=960, height=720, face_cx=520, face_cy=310, face_rx=95, face_ry=122, seed=21
    )
    resp_2x = client.post(
        "/api/enhance",
        data={
            "scale": 2,
            "mode": "natural",
            "denoise": 0.35,
            "sharpen": 0.30,
            "naturalness": 0.75,
            "face_protect": "true",
            "output_format": "jpeg",
            "jpeg_quality": 92,
        },
        files={"file": ("photo_960x720.png", png_960, "image/png")},
    )
    assert resp_2x.status_code == 200
    assert int(resp_2x.headers["X-Output-Width"]) == 1920
    assert int(resp_2x.headers["X-Output-Height"]) == 1440
    out_2x = Image.open(BytesIO(resp_2x.content))
    assert out_2x.size == (1920, 1440)

    # 2) 800x600 -> 4x (3200x2400) high-resolution 4x super-resolution
    png_800 = make_step_edge_and_noise_image(width=800, height=600, seed=33)
    resp_4x = client.post(
        "/api/enhance",
        data={
            "scale": 4,
            "mode": "detail",
            "denoise": 0.35,
            "sharpen": 0.35,
            "naturalness": 0.75,
            "face_protect": "true",
            "output_format": "jpeg",
            "jpeg_quality": 92,
        },
        files={"file": ("photo_800x600.png", png_800, "image/png")},
    )
    assert resp_4x.status_code == 200
    assert int(resp_4x.headers["X-Output-Width"]) == 3200
    assert int(resp_4x.headers["X-Output-Height"]) == 2400
    out_4x = Image.open(BytesIO(resp_4x.content))
    assert out_4x.size == (3200, 2400)


def test_heic_conversion_and_smart_crop_and_enhance(client: LiveHTTPTestClient) -> None:
    """
    Verify Apple .HEIC / .HEIF files (including EXIF Orientation=6 rotation) work end-to-end
    across `/api/convert-heic`, `/api/smart-crop`, and `/api/enhance`.
    """
    import pillow_heif

    pillow_heif.register_heif_opener()

    # Create a landscape 160x120 image with EXIF Orientation=6 (90 deg CW -> displayed as 120x160 portrait!)
    raw_arr = np.zeros((120, 160, 3), dtype=np.uint8)
    raw_arr[:, :80] = [225, 110, 75]
    raw_arr[:, 80:] = [45, 130, 210]
    pil_img = Image.fromarray(raw_arr, mode="RGB")

    exif = pil_img.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW -> 120x160

    heic_buf = BytesIO()
    pil_img.save(heic_buf, format="HEIF", quality=92, exif=exif.tobytes())
    heic_bytes = heic_buf.getvalue()
    assert len(heic_bytes) > 64

    # 1) Health reports heic_supported = True
    health = client.get("/api/health").json()
    assert health.get("heic_supported") is True

    # 2) /api/convert-heic -> PNG & JPEG with EXIF orientation transposed (120x160)
    resp_conv = client.post(
        "/api/convert-heic",
        data={"output_format": "png"},
        files={"file": ("IMG_4821.HEIC", heic_bytes, "image/heic")},
    )
    assert resp_conv.status_code == 200
    assert resp_conv.headers["content-type"].startswith("image/png")
    assert int(resp_conv.headers["X-Output-Width"]) == 120
    assert int(resp_conv.headers["X-Output-Height"]) == 160
    conv_pil = Image.open(BytesIO(resp_conv.content))
    assert conv_pil.size == (120, 160)

    # 3) /api/smart-crop directly on .HEIC
    resp_crop = client.post(
        "/api/smart-crop",
        data={"target_width": 1080, "target_height": 1350},
        files={"file": ("IMG_4821.HEIC", heic_bytes, "application/octet-stream")},
    )
    assert resp_crop.status_code == 200
    crop_json = resp_crop.json()
    assert crop_json["source_size"] == {"width": 120, "height": 160}

    # 4) /api/enhance 2x directly on .HEIC -> 240x320
    resp_enh = client.post(
        "/api/enhance",
        data={"scale": 2, "mode": "natural", "output_format": "jpeg", "jpeg_quality": 92},
        files={"file": ("IMG_4821.HEIC", heic_bytes, "image/heic")},
    )
    assert resp_enh.status_code == 200
    assert int(resp_enh.headers["X-Output-Width"]) == 240
    assert int(resp_enh.headers["X-Output-Height"]) == 320






def test_realesrgan_compute_budget_falls_back_for_large_sources(monkeypatch) -> None:
    """Sources above the Real-ESRGAN CPU budget must use the fast guided-pyramid engine instead of
    running native-4x inference for many minutes."""
    import app.model_manager as mm
    from app.enhancer import enhance_image_bytes

    monkeypatch.setattr(mm, "SR_MAX_SOURCE_PIXELS", 64 * 48 - 1)
    assert not mm.onnx_manager.realesr_fits(48, 64)
    assert mm.onnx_manager.realesr_fits(40, 40)

    png_bytes = make_step_edge_and_noise_image(width=64, height=48)
    res = enhance_image_bytes(png_bytes, scale=2, output_format="png")
    assert "realesr" not in res.engine_used
    assert (res.output_width, res.output_height) == (128, 96)


def test_enhance_progress_and_cancel_endpoints(client: LiveHTTPTestClient) -> None:
    """Verify `/api/enhance-progress` and `/api/enhance-cancel` contract (unknown, done, pre-cancel -> 499)."""
    # 1) Unknown job_id always returns HTTP 200 with status="unknown"
    r_unk = client.get("/api/enhance-progress?job_id=unknown-job-xyz")
    assert r_unk.status_code == 200
    j_unk = r_unk.json()
    assert j_unk["job_id"] == "unknown-job-xyz"
    assert j_unk["status"] == "unknown"
    assert j_unk["pct"] == 0
    assert j_unk["tile_done"] == 0
    assert j_unk["tile_total"] == 0

    # 2) Completed enhance job populates progress -> status="done", pct=100, tile_done == tile_total >= 1
    png_bytes = make_step_edge_and_noise_image(width=80, height=60, seed=12)
    jid_ok = "job-complete-test-01"
    r_ok = client.post(
        "/api/enhance",
        data={"scale": 2, "mode": "natural", "output_format": "png", "job_id": jid_ok},
        files={"file": ("small.png", png_bytes, "image/png")},
    )
    assert r_ok.status_code == 200
    p_ok = client.get(f"/api/enhance-progress?job_id={jid_ok}").json()
    assert p_ok["status"] == "done"
    assert p_ok["pct"] == 100
    assert p_ok["tile_total"] >= 1
    assert p_ok["tile_done"] == p_ok["tile_total"]

    # 3) Cancel via query param + pre-cancelled job immediately aborts with HTTP 499
    jid_cancel_q = "job-cancel-query-02"
    rc_q = client.post(f"/api/enhance-cancel?job_id={jid_cancel_q}")
    assert rc_q.status_code == 200
    assert rc_q.json().get("ok") is True

    r_499_q = client.post(
        "/api/enhance",
        data={"scale": 2, "output_format": "png", "job_id": jid_cancel_q},
        files={"file": ("small.png", png_bytes, "image/png")},
    )
    assert r_499_q.status_code == 499
    assert client.get(f"/api/enhance-progress?job_id={jid_cancel_q}").json()["status"] == "cancelled"

    # 4) Cancel via JSON body also works identically
    jid_cancel_j = "job-cancel-json-03"
    rc_j = client.post("/api/enhance-cancel", json={"job_id": jid_cancel_j})
    assert rc_j.status_code == 200
    assert rc_j.json().get("ok") is True

    r_499_j = client.post(
        "/api/enhance",
        data={"scale": 2, "output_format": "png", "job_id": jid_cancel_j},
        files={"file": ("small.png", png_bytes, "image/png")},
    )
    assert r_499_j.status_code == 499


def test_realesrgan_proxy_hybrid_for_large_sources(monkeypatch) -> None:
    """Photos above direct CPU budget (when budget >= 16384 px) use Smart Proxy/Hybrid Real-ESRGAN
    instead of disabling neural super-resolution completely."""
    import app.model_manager as mm
    from app.enhancer import enhance_image_bytes
    from app.vision_ops import sobel_gradient_magnitude

    # Budget = 20,000 px (~141x141), source = 200x160 = 32,000 px (> budget -> triggers Proxy/Hybrid SR)
    monkeypatch.setattr(mm, "SR_MAX_SOURCE_PIXELS", 20_000)
    monkeypatch.setattr(mm, "SR_PROXY_TARGET_PIXELS", 17_500)
    assert not mm.onnx_manager.realesr_fits(160, 200)
    assert mm.onnx_manager.realesr_can_proxy(160, 200)

    # Create blurry architectural frame at 200x160
    hi = np.full((320, 400, 3), [220, 195, 165], dtype=np.uint8)
    hi[60:270, 90:230] = [85, 65, 55]
    hi[80:250:28, 110:210:22] = [25, 22, 20]
    low = Image.fromarray(hi, mode="RGB").resize((200, 160), resample=Image.Resampling.BILINEAR)
    buf = BytesIO()
    low.save(buf, format="JPEG", quality=60)
    blurry = buf.getvalue()

    res_2x = enhance_image_bytes(
        blurry, scale=2, mode="detail", sharpen=0.65, naturalness=0.35, face_protect=False, output_format="png"
    )
    assert res_2x.engine_used.startswith("onnx-proxy-hybrid:realesr")
    assert (res_2x.output_width, res_2x.output_height) == (400, 320)

    out_2x = np.asarray(Image.open(BytesIO(res_2x.image_bytes)).convert("RGB"), dtype=np.float32)
    lanc_2x = np.asarray(
        Image.open(BytesIO(blurry)).convert("RGB").resize((400, 320), resample=Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    gt_grad = sobel_gradient_magnitude(hi.astype(np.float32).mean(axis=2))
    edge_mask = gt_grad > np.percentile(gt_grad, 90)
    assert float(sobel_gradient_magnitude(out_2x.mean(axis=2))[edge_mask].mean()) > (
        float(sobel_gradient_magnitude(lanc_2x.mean(axis=2))[edge_mask].mean()) * 1.15
    )


def test_strip_inplace_enhance_and_pyramid_low_memory_zero_seam(monkeypatch) -> None:
    """Verify streaming `upscale_guided_pyramid_tiled` uses < 25 MB working RAM and in-place strip
    enhancement (`prev_raw_tail`) has zero seam discontinuity across strip boundaries."""
    import tracemalloc
    import app.model_manager as mm
    from app.enhancer import enhance_image_bytes, upscale_guided_pyramid_tiled

    # 1) Streaming guided-pyramid 4x on 340x260 -> 1360x1040 (multi-tile in both X and Y)
    w, h = 340, 260
    xx = np.linspace(35.0, 215.0, w, dtype=np.float32)[None, :]
    yy = np.linspace(45.0, 200.0, h, dtype=np.float32)[:, None]
    grad = np.clip(np.rint(np.dstack([xx + 0.0 * yy, 0.5 * (xx + yy), yy + 0.0 * xx])), 0, 255).astype(np.uint8)

    tracemalloc.start()
    up = upscale_guided_pyramid_tiled(grad, scale=4, tile_size=160, overlap=16)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert up.shape == (h * 4, w * 4, 3)
    working_mb = (peak - up.nbytes) / (1024 * 1024)
    assert working_mb < 25.0, f"Pyramid working memory too high: {working_mb:.1f} MB"

    up_f = up.astype(np.float32)
    assert float(np.abs(np.diff(up_f.mean(axis=0), axis=0)).max()) < 1.5
    assert float(np.abs(np.diff(up_f.mean(axis=1), axis=0)).max()) < 1.5

    # 2) Full in-place strip path (`up_w * up_h > 400_000`: 360x320 -> 2x = 720x640 = 460,800 px)
    monkeypatch.setattr(mm, "SR_MAX_SOURCE_PIXELS", 0)  # Fast deterministic path to isolate Step 4/5 strips
    w2, h2 = 360, 320
    xx2 = np.linspace(40.0, 210.0, w2, dtype=np.float32)[None, :]
    yy2 = np.linspace(50.0, 195.0, h2, dtype=np.float32)[:, None]
    grad2 = np.clip(np.rint(np.dstack([xx2 + 0.0 * yy2, 0.5 * (xx2 + yy2), yy2 + 0.0 * xx2])), 0, 255).astype(np.uint8)
    res = enhance_image_bytes(_encode_png(grad2), scale=2, mode="detail", sharpen=0.75, naturalness=0.5)
    out2 = np.asarray(Image.open(BytesIO(res.image_bytes)).convert("RGB"), dtype=np.float32)
    assert out2.shape == (640, 720, 3)
    # Strip boundary occurs at y = 256 (strip_src_h = 128 * 2) -> verify zero seam jump!
    row_step = float(np.abs(np.diff(out2.mean(axis=1), axis=0)).max())
    assert row_step < 1.8, f"Detected strip boundary seam in in-place enhancer: {row_step}"


def test_scale_aware_sharpening_visible_in_fit_view(monkeypatch) -> None:
    """Verify scale-matched `local_min_max_2d(radius=max(1, scale))` preserves `detail_mid` clarity so
    sharpening produces a clear, monotonic difference even when viewed downscaled in Fit ('Sığdır') mode."""
    import app.model_manager as mm
    from app.enhancer import enhance_image_bytes
    from app.vision_ops import sobel_gradient_magnitude

    monkeypatch.setattr(mm, "SR_MAX_SOURCE_PIXELS", 0)  # Isolate Step 4/5 sharpening math across 1x/2x/4x quickly
    rng = np.random.default_rng(42)
    w, h = 140, 100
    img = np.full((h, w, 3), 128.0, dtype=np.float32)
    for x in range(12, w - 12, 16):
        img[12 : h - 12, x : x + 6] = [190, 185, 178]
        img[12 : h - 12, x + 6 : x + 12] = [68, 72, 78]
    # Soften so medium-scale deblurring has real edges to restore
    pil_blur = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB").resize(
        (w // 2, h // 2), resample=Image.Resampling.BILINEAR
    ).resize((w, h), resample=Image.Resampling.BILINEAR)
    raw = _encode_png(np.asarray(pil_blur, dtype=np.uint8))

    for scale in (1, 2, 4):
        r0 = enhance_image_bytes(raw, scale=scale, mode="detail", denoise=0.1, sharpen=0.0, naturalness=0.65, face_protect=False)
        r1 = enhance_image_bytes(raw, scale=scale, mode="detail", denoise=0.1, sharpen=0.95, naturalness=0.65, face_protect=False)
        im0 = np.asarray(
            Image.open(BytesIO(r0.image_bytes)).convert("RGB").resize((w, h), resample=Image.Resampling.BOX),
            dtype=np.float32,
        )
        im1 = np.asarray(
            Image.open(BytesIO(r1.image_bytes)).convert("RGB").resize((w, h), resample=Image.Resampling.BOX),
            dtype=np.float32,
        )
        # Measure RMS edge acutance (L2 gradient energy): strictly increases as blurred ramps steepen
        # without rewarding halo overshoot (unlike L1 total variation which is invariant for monotone edges).
        rms0 = float(np.sqrt(np.mean(sobel_gradient_magnitude(im0.mean(axis=2)) ** 2)))
        rms1 = float(np.sqrt(np.mean(sobel_gradient_magnitude(im1.mean(axis=2)) ** 2)))
        assert rms1 > rms0 * 1.07, f"Fit-view RMS acutance gain too weak at {scale}x: {rms1:.2f} vs {rms0:.2f}"
        # Also confirm zero halo clipping on the 68..190 stripes
        assert float(im1.max()) <= 202.0 and float(im1.min()) >= 56.0


def test_serve_frontend_proxy_streaming_and_endpoints(monkeypatch) -> None:
    """Verify `serve_frontend.py` uses 600s timeout and streams `/api/enhance-progress` and `/api/enhance-cancel`."""
    import http.server
    import json
    import urllib.request
    import serve_frontend

    assert serve_frontend.PROXY_TIMEOUT_SEC == 600
    assert serve_frontend.STREAM_CHUNK_BYTES == 65536

    # Spin up tiny ephemeral mock backend + proxy on port 0, test, and shut both down cleanly
    class _MockBackend(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            payload = json.dumps({"path": self.path, "status": "running", "pct": 42}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(ln) if ln > 0 else b""
            payload = json.dumps({"ok": True, "path": self.path, "body_len": len(body)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    mock_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockBackend)
    proxy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve_frontend.StudioSPAHandler)
    monkeypatch.setattr(serve_frontend, "BACKEND_ORIGIN", f"http://127.0.0.1:{mock_srv.server_address[1]}")

    t_mock = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    t_proxy = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    t_mock.start()
    t_proxy.start()
    try:
        base = f"http://127.0.0.1:{proxy_srv.server_address[1]}"
        with urllib.request.urlopen(f"{base}/api/enhance-progress?job_id=abc123", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["path"] == "/api/enhance-progress?job_id=abc123"
            assert data["pct"] == 42

        req = urllib.request.Request(
            f"{base}/api/enhance-cancel?job_id=abc123",
            data=b'{"job_id":"abc123"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["ok"] is True
            assert data["path"] == "/api/enhance-cancel?job_id=abc123"
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        mock_srv.shutdown()
        mock_srv.server_close()
        t_proxy.join(timeout=2)
        t_mock.join(timeout=2)


def test_face_mask_does_not_spread_over_warm_general_photo() -> None:
    """One detected face must not turn every warm (beige/wood/sunset) pixel of a general photo into 'skin',
    which previously suppressed sharpening across ~90% of the frame."""
    from app.enhancer import build_face_skin_protection_mask

    h, w = 288, 384
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = [200, 160, 120]  # warm beige wall: strongly 'skin-like' in YCrCb
    face = (150, 70, 60, 76)
    fx, fy, fw, fh = face
    rgb[fy : fy + fh, fx : fx + fw] = [215, 165, 138]
    mask = build_face_skin_protection_mask(rgb, [face], mode="natural")
    assert mask is not None
    far = np.ones((h, w), dtype=bool)
    far[max(0, fy - fh) : fy + 2 * fh, max(0, fx - fw) : fx + 2 * fw] = False
    assert float(mask[far].mean()) < 0.05, "skin protection leaked onto background far from the face"
    assert float(mask[fy + fh // 3 : fy + 2 * fh // 3, fx + fw // 3 : fx + 2 * fw // 3].mean()) > 0.3


def test_proxy_hybrid_restores_full_high_frequency_band() -> None:
    """Proxied (large) photos must keep the original's fine detail: fusing `orig - up(proxy)` back at full gain
    must reproduce the original exactly when the SR output equals the plain upscaled proxy at 1x."""
    from app.model_manager import onnx_manager
    from app.vision_ops import resize_rgb_u8

    yy, xx = np.mgrid[0:96, 0:128].astype(np.float32)
    fine = 14.0 * np.sin(xx * 1.9) * np.cos(yy * 1.7)  # fabric/hair-like detail above the proxy's Nyquist
    orig = np.clip(np.stack([120 + xx * 0.5 + fine, 100 + yy * 0.6 + fine, 90 + fine], -1), 0, 255).astype(np.uint8)
    proxy_in = resize_rgb_u8(orig, 64, 48, method="area")
    sr_out = resize_rgb_u8(proxy_in, 128, 96, method="lanczos")
    before = float(np.mean(np.abs(sr_out.astype(np.float32) - orig)))
    onnx_manager._fuse_proxy_high_freq(sr_out, orig, proxy_in)
    after = float(np.mean(np.abs(sr_out.astype(np.float32) - orig)))
    assert after < 0.5 * before


def test_face_restore_alignment_roundtrip_and_blend(monkeypatch) -> None:
    """With an identity 'restorer', align -> restore -> inverse-warp paste-back must leave the face intact
    (no shift/scale bugs), and a constant-gray restorer must only change pixels inside the face region."""
    import app.face_restore as fr

    class _Meta:
        name = "input"
        shape = [1, 3, 512, 512]

    class _Identity:
        def get_inputs(self):
            return [_Meta()]

        def run(self, _outs, feed):
            return [feed["input"]]

    class _Gray(_Identity):
        def run(self, _outs, feed):
            return [np.zeros_like(feed["input"])]

    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.clip(np.stack([128 + 60 * np.sin(xx / 9), 110 + 50 * np.cos(yy / 7), 90 + 0 * xx], -1), 0, 255).astype(
        np.uint8
    )
    lm = np.array([[290, 200], [350, 200], [320, 235], [295, 270], [345, 270]], dtype=np.float32)
    monkeypatch.setattr(fr, "is_available", lambda: True)
    monkeypatch.setattr(fr, "detect_face_landmarks", lambda _rgb: [lm.copy()])

    monkeypatch.setattr(fr, "_get_session", lambda: ("identity", _Identity(), 512))
    out = img.copy()
    assert fr.restore_faces_inplace(out, strength=1.0) == 1
    face = (slice(170, 300), slice(270, 370))
    assert float(np.mean(np.abs(out[face].astype(np.float32) - img[face]))) < 4.0

    monkeypatch.setattr(fr, "_get_session", lambda: ("gray", _Gray(), 512))
    monkeypatch.setattr(fr, "MAX_FACE_CHANGE", 1000.0)  # geometry check: let the gray face fully through
    out2 = img.copy()
    fr.restore_faces_inplace(out2, strength=1.0)
    # face replaced (dark thin lines may be kept by the hair/occluder guard, hence not ~0)
    assert float(np.mean(np.abs(out2[face].astype(np.float32) - 127.5))) < 20.0
    assert float(np.mean(np.abs(img[face].astype(np.float32) - 127.5))) > 35.0
    assert np.array_equal(out2[:60], img[:60]) and np.array_equal(out2[:, :120], img[:, :120])  # far areas untouched
    assert 0.39 < fr.strength_for(1.0, "natural") < 0.41 and fr.strength_for(0.0, "natural") == 1.0



def test_face_restore_change_is_soft_limited(monkeypatch) -> None:
    """GFPGAN may sharpen but must not invent large new structures: per-pixel change is soft-limited."""
    import app.face_restore as fr

    class _Meta:
        name = "input"
        shape = [1, 3, 512, 512]

    class _White:
        def get_inputs(self):
            return [_Meta()]

        def run(self, _outs, feed):
            return [np.ones_like(feed["input"])]

    img = np.full((480, 640, 3), 60, dtype=np.uint8)
    lm = np.array([[290, 200], [350, 200], [320, 235], [295, 270], [345, 270]], dtype=np.float32)
    monkeypatch.setattr(fr, "is_available", lambda: True)
    monkeypatch.setattr(fr, "detect_face_landmarks", lambda _rgb: [lm.copy()])
    monkeypatch.setattr(fr, "_get_session", lambda: ("white", _White(), 512))
    out = img.copy()
    fr.restore_faces_inplace(out, strength=1.0)
    assert int(out.max()) <= 60 + int(fr.MAX_FACE_CHANGE) + 1


def test_auto_tune_analysis_blur_and_learning(monkeypatch, tmp_path) -> None:
    """Mini-AI: blurry photos get more sharpening than crisp ones, and user choices shift future suggestions."""
    import app.auto_tune as at

    monkeypatch.setattr(at, "HISTORY_PATH", tmp_path / "hist.json")
    yy, xx = np.mgrid[0:384, 0:512].astype(np.float32)
    crisp = np.clip(np.stack([128 + 90 * np.sign(np.sin(xx / 6)) * (yy > 40)] * 3, -1), 0, 255).astype(np.uint8)
    blurry = np.asarray(Image.fromarray(crisp).resize((128, 96), Image.BILINEAR).resize((512, 384), Image.BICUBIC))

    def _png(a: np.ndarray) -> bytes:
        buf = BytesIO()
        Image.fromarray(a).save(buf, "PNG")
        return buf.getvalue()

    s_crisp = at.suggest(_png(crisp))
    s_blur = at.suggest(_png(blurry))
    assert s_blur["features"]["blur"] > s_crisp["features"]["blur"] + 0.2
    assert s_blur["settings"]["sharpen"] > s_crisp["settings"]["sharpen"]

    chosen = dict(s_blur["suggested"])
    chosen["naturalness"] = min(0.95, s_blur["suggested"]["naturalness"] + 0.3)
    for _ in range(3):
        at.record_choice(s_blur["features"], s_blur["suggested"], chosen)
    again = at.suggest(_png(blurry))
    assert again["learned_from"] >= 1
    assert again["settings"]["naturalness"] > s_blur["settings"]["naturalness"] + 0.1


def test_face_restore_out_of_memory_returns_photo_with_visible_warning(monkeypatch) -> None:
    """ONNX Runtime 'bad allocation' during GFPGAN must not fail the job (HTTP 500): retry, then return the
    enhanced photo with a visible warning instead of silently skipping."""
    import app.enhancer as enh
    import app.face_restore as fr

    calls = {"n": 0}

    def _boom(*_a, **_k):
        calls["n"] += 1
        raise RuntimeError("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : bad allocation")

    monkeypatch.setattr(fr, "FACE_RESTORE_ENABLED", True)
    monkeypatch.setattr(fr, "is_available", lambda: True)
    monkeypatch.setattr(fr, "has_enough_memory", lambda: True)
    monkeypatch.setattr(fr, "restore_faces_inplace", _boom)
    monkeypatch.setattr(enh.time, "sleep", lambda _s: None)
    png_bytes, _ = make_portrait_image(width=160, height=120, face_cx=80, face_cy=58, face_rx=26, face_ry=34)
    res = enh.enhance_image_bytes(png_bytes, scale=1, output_format="png")
    assert calls["n"] == 4
    assert "bellek" in res.warning.lower()
    assert res.image_bytes[:4] == b"\x89PNG"


def test_gfpgan_comes_only_from_official_tencentarc_release() -> None:
    """The face model must be fetched from TencentARC's official release only (no third-party re-hosting)."""
    import app.face_restore as fr

    assert fr.OFFICIAL_PTH_URL.startswith("https://github.com/TencentARC/GFPGAN/releases/download/")
    src = Path(fr.__file__).read_text(encoding="utf-8")
    assert "facefusion" not in src.lower() and "bilkod-studio/releases" not in src
    assert (Path(fr.__file__).resolve().parent.parent / "tools" / "gfpgan_export.py").exists()
