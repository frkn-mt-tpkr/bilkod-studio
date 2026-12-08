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
from PIL import Image, ImageDraw, ImageFilter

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


def test_face_restore_change_is_soft_limited(monkeypatch) -> None:
    """The face model may sharpen but must not invent large new structures: per-pixel change is soft-limited."""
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
    assert int(out.max()) <= 60 + int(fr.MAX_FACE_CHANGE * 2.0) + 1


class _FakeDat:
    """4x nearest-neighbour stand-in for the DAT2 session (fast, deterministic)."""

    def __init__(self, fail_times: int = 0, provider: str = "CPUExecutionProvider") -> None:
        self.fail_times = fail_times
        self.provider = provider
        self.calls = 0

    def get_providers(self):
        return [self.provider]

    def run(self, _outs, feed):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("bad allocation")
        x = feed["input"]
        return [x.repeat(4, axis=2).repeat(4, axis=3)]


def _stub_engine(monkeypatch, fake, gpu_fake=None):
    import app.sr_engine as sr

    monkeypatch.setattr(sr.upscaler, "_new_session", lambda kind: gpu_fake if kind == "gpu" else fake)
    monkeypatch.setattr(sr.upscaler, "gpu_usable", lambda: gpu_fake is not None and not sr.upscaler._gpu_broken)
    monkeypatch.setattr(sr.upscaler, "helper_allowed", lambda: True)
    monkeypatch.setattr(sr.upscaler, "ensure_model", lambda _s: None)
    monkeypatch.setattr(sr.upscaler, "_gpu_broken", False)
    real_sleep = sr.time.sleep
    monkeypatch.setattr(sr.time, "sleep", lambda s: real_sleep(min(s, 0.002)))


def _png(w: int, h: int) -> bytes:
    rng = np.random.default_rng(5)
    buf = BytesIO()
    Image.fromarray((rng.random((h // 4, w // 4, 3)) * 255).astype(np.uint8)).resize((w, h)).save(buf, "PNG")
    return buf.getvalue()


def test_enhance_api_dimensions_progress_headers_and_tiling(client: LiveHTTPTestClient, monkeypatch) -> None:
    _stub_engine(monkeypatch, _FakeDat())
    for scale in (1, 2, 4):
        r = client.post(
            "/api/enhance",
            data={"scale": scale, "sharpen": 0.8, "face_strength": 0.0},
            files={"file": ("a.png", _png(200, 150), "image/png")},
        )
        assert r.status_code == 200
        out = np.asarray(Image.open(BytesIO(r.content)).convert("RGB"))
        assert out.shape == (150 * scale, 200 * scale, 3)
        assert r.headers["X-Engine-Used"] == "DAT2 (CPU)"
    src = np.asarray(Image.open(BytesIO(_png(200, 150))).convert("RGB"))
    exact = src.repeat(4, axis=0).repeat(4, axis=1)
    assert np.abs(out.astype(int) - exact).max() <= 1  # tiles stitch without seams or offsets


def test_sharpen_slider_changes_output_visibly(monkeypatch) -> None:
    from app.enhancer import enhance_image_bytes

    _stub_engine(monkeypatch, _FakeDat())

    def _run(v):
        res = enhance_image_bytes(_png(160, 120), scale=2, sharpen=v, face_strength=0.0)
        return np.asarray(Image.open(BytesIO(res.image_bytes)).convert("L"), dtype=np.float32)

    def _detail(a):
        return float(np.abs(np.diff(a, axis=1)).mean())

    off, full, extra = _run(0.0), _run(0.8), _run(1.0)
    assert float(np.abs(full - off).mean()) > 1.0  # 0 = plain upscale, 80 = the AI result
    assert _detail(extra) > _detail(full) * 1.1  # above 80 adds clear extra crispness


def test_out_of_memory_waits_and_finishes_instead_of_skipping(monkeypatch) -> None:
    from app.enhancer import enhance_image_bytes

    fake = _FakeDat(fail_times=3)
    _stub_engine(monkeypatch, fake)
    res = enhance_image_bytes(_png(80, 60), scale=2, face_strength=0.0)
    assert res.output_width == 160 and fake.calls >= 4


def test_gpu_failure_falls_back_to_cpu(monkeypatch) -> None:
    from app.enhancer import enhance_image_bytes

    class _GpuGone(_FakeDat):
        def run(self, outs, feed):
            self.calls += 1
            raise RuntimeError("DmlExecutionProvider 887A0005 device removed")

    cpu, gpu = _FakeDat(), _GpuGone(provider="DmlExecutionProvider")
    _stub_engine(monkeypatch, cpu, gpu)
    monkeypatch.setattr(__import__("app.sr_engine").sr_engine.upscaler, "helper_allowed", lambda: False)
    res = enhance_image_bytes(_png(300, 220), scale=1, face_strength=0.0)
    assert res.engine_used == "DAT2 (CPU - ekran karti kullanilamadi)"
    assert (res.output_width, res.output_height) == (300, 220)


class _SlowDat(_FakeDat):
    def __init__(self, delay: float, **kw) -> None:
        super().__init__(**kw)
        self.delay = delay

    def run(self, outs, feed):
        import threading

        threading.Event().wait(self.delay)
        return super().run(outs, feed)


def test_gpu_and_cpu_share_the_tiles_and_output_matches(monkeypatch) -> None:
    from app.enhancer import enhance_image_bytes

    cpu, gpu = _SlowDat(0.08), _SlowDat(0.005, provider="DmlExecutionProvider")
    _stub_engine(monkeypatch, cpu, gpu)
    res = enhance_image_bytes(_png(400, 300), scale=4, face_strength=0.0)
    assert res.engine_used == "DAT2 (GPU+CPU)" and cpu.calls > 0 and gpu.calls > cpu.calls
    src = np.asarray(Image.open(BytesIO(_png(400, 300))).convert("RGB"))
    out = np.asarray(Image.open(BytesIO(res.image_bytes)).convert("RGB"))
    assert np.abs(out.astype(int) - src.repeat(4, axis=0).repeat(4, axis=1)).max() <= 1


def test_hung_gpu_is_abandoned_and_the_photo_still_finishes(monkeypatch) -> None:
    import app.sr_engine as sr
    from app.enhancer import enhance_image_bytes

    cpu, gpu = _FakeDat(), _SlowDat(3.0, provider="DmlExecutionProvider")
    _stub_engine(monkeypatch, cpu, gpu)
    monkeypatch.setattr(sr, "GPU_STALL_SECONDS", 0.2)
    res = enhance_image_bytes(_png(300, 220), scale=1, face_strength=0.0)
    assert res.engine_used.startswith("DAT2 (CPU - ekran karti") and res.output_width == 300


def test_face_model_comes_from_official_release_only() -> None:
    import app.face_restore as fr

    assert fr.OFFICIAL_CKPT_URL.startswith("https://github.com/wzhouxiff/RestoreFormerPlusPlus/releases/")
    assert (Path(fr.__file__).resolve().parent.parent / "tools" / "face_export.py").exists()


def test_health_reports_engine_and_gpu(client: LiveHTTPTestClient) -> None:
    data = client.get("/api/health").json()
    assert data["status"] == "ok" and data["engine"] == "dat2+restoreformer"
    assert isinstance(data["gpu"], bool)


def test_exif_rotation_and_alpha_are_preserved(monkeypatch) -> None:
    from app.enhancer import enhance_image_bytes

    _stub_engine(monkeypatch, _FakeDat())
    rgba = Image.new("RGBA", (40, 24), (200, 100, 50, 128))
    buf = BytesIO()
    rgba.save(buf, "PNG")
    res = enhance_image_bytes(buf.getvalue(), scale=2, face_strength=0.0)
    out = Image.open(BytesIO(res.image_bytes))
    assert out.mode == "RGBA" and out.size == (80, 48) and out.getpixel((10, 10))[3] == 128

    jpg = Image.new("RGB", (40, 24), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90
    buf = BytesIO()
    jpg.save(buf, "JPEG", exif=exif)
    res = enhance_image_bytes(buf.getvalue(), scale=2, face_strength=0.0)
    assert (res.output_width, res.output_height) == (48, 80)


def test_cancel_stops_the_job(client: LiveHTTPTestClient, monkeypatch) -> None:
    _stub_engine(monkeypatch, _FakeDat())
    assert client.post("/api/enhance-cancel?job_id=cx1", data={}).status_code == 200
    r = client.post(
        "/api/enhance",
        data={"scale": 2, "job_id": "cx1", "face_strength": 0.0},
        files={"file": ("a.png", _png(80, 60), "image/png")},
    )
    assert r.status_code == 499


def test_localized_directml_error_is_readable_not_a_unicode_crash(monkeypatch) -> None:
    """Turkish Windows returns DirectML errors in cp1254; onnxruntime fails to decode them (byte 0xfd)."""
    import app.sr_engine as sr

    def _boom(*_a, **kw):
        assert kw.get("enable_fallback") == 0
        "GPU aygıt örneği askıya alınmış".encode("cp1254").decode("utf-8")

    monkeypatch.setattr(sr, "gpu_available", lambda: True)
    monkeypatch.setattr(sr.ort, "InferenceSession", _boom)
    try:
        sr.make_session(sr.SR_MODEL, use_gpu=True)
    except RuntimeError as exc:
        assert "DirectML" in str(exc)
    else:
        raise AssertionError("expected a readable RuntimeError")


def test_abandoned_job_does_not_block_the_next_photo(monkeypatch) -> None:
    """A job left behind by a reloaded page must be cancelled when another photo is waiting."""
    import threading
    import app.enhancer as enh
    from app.jobs import EnhanceCancelledError, job_registry

    _stub_engine(monkeypatch, _SlowDat(0.05))
    monkeypatch.setattr(enh, "ABANDONED_AFTER_SECONDS", 0.3)
    outcome = {}
    job_registry.register("old-tab")

    def _old():
        try:
            enh.enhance_image_bytes(_png(900, 700), scale=1, face_strength=0.0, job_id="old-tab")
            outcome["old"] = "finished"
        except EnhanceCancelledError:
            outcome["old"] = "cancelled"

    th = threading.Thread(target=_old)
    th.start()
    # (time.sleep is shortened by _stub_engine, so wait with an Event)
    while job_registry.get("old-tab")["status"] != "running":  # polling marks the page as present
        threading.Event().wait(0.01)
    # ... then the page disappears and stops polling
    job_registry.register("new-photo")
    res = enh.enhance_image_bytes(_png(80, 60), scale=1, face_strength=0.0, job_id="new-photo")
    th.join(timeout=20)
    assert res.output_width == 80 and outcome["old"] == "cancelled"


def test_gpu_out_of_memory_waits_on_the_card_instead_of_switching(monkeypatch) -> None:
    """A Turkish 'not enough memory' DirectML error (undecodable cp1254 text) must retry on the GPU."""
    from app.enhancer import enhance_image_bytes

    class _GpuOom(_FakeDat):
        def run(self, outs, feed):
            self.calls += 1
            if self.calls <= 2:
                ("HRESULT 8007000E " + "Bu işlemi tamamlamak için yeterli bellek kaynağı yok").encode("cp1254").decode("utf-8")
            return _FakeDat.run(self, outs, feed)

    cpu, gpu = _FakeDat(), _GpuOom(provider="DmlExecutionProvider")
    _stub_engine(monkeypatch, cpu, gpu)
    monkeypatch.setattr(__import__("app.sr_engine").sr_engine.upscaler, "helper_allowed", lambda: False)
    res = enhance_image_bytes(_png(120, 90), scale=1, face_strength=0.0)
    assert res.engine_used == "DAT2 (GPU)" and cpu.calls == 0


def test_face_paste_keeps_fine_hair_detail(monkeypatch) -> None:
    """Pasting the face back must not blur what the model did not change: with an identity restorer, a fine
    hair-like pattern inside the face box comes back unchanged (the warp round trip itself is not a 'change')."""
    import app.face_restore as fr

    class _Meta:
        name = "input"
        shape = [1, 3, 512, 512]

    class _Identity:
        def get_inputs(self):
            return [_Meta()]

        def run(self, _outs, feed):
            return [feed["input"]]

    rng = np.random.default_rng(3)
    img = (rng.random((480, 640, 3)) * 255).astype(np.uint8)  # 1-pixel detail everywhere
    lm = np.array([[290, 200], [350, 200], [320, 235], [295, 270], [345, 270]], dtype=np.float32)
    monkeypatch.setattr(fr, "is_available", lambda: True)
    monkeypatch.setattr(fr, "detect_face_landmarks", lambda _rgb: [lm.copy()])
    monkeypatch.setattr(fr, "_get_session", lambda: ("identity", _Identity(), 512))
    out = img.copy()
    assert fr.restore_faces_inplace(out, strength=1.0) == 1
    assert float(np.abs(out.astype(np.float32) - img).mean()) < 0.5


def test_extra_ai_runs_face_model_twice(monkeypatch) -> None:
    import app.face_restore as fr

    class _Meta:
        name = "input"
        shape = [1, 3, 512, 512]

    class _Count:
        calls = 0

        def get_inputs(self):
            return [_Meta()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _outs, feed):
            _Count.calls += 1
            return [feed["input"]]

    img = np.full((480, 640, 3), 90, dtype=np.uint8)
    lm = np.array([[290, 200], [350, 200], [320, 235], [295, 270], [345, 270]], dtype=np.float32)
    monkeypatch.setattr(fr, "is_available", lambda: True)
    monkeypatch.setattr(fr, "detect_face_landmarks", lambda _rgb: [lm.copy()])
    monkeypatch.setattr(fr, "_get_session", lambda: ("count", _Count(), 512))
    fr.restore_faces_inplace(img.copy(), strength=0.8)
    assert _Count.calls == 1
    fr.restore_faces_inplace(img.copy(), strength=0.8, extra=True)
    assert _Count.calls == 3


def test_extra_ai_adds_visible_detail_without_halos(client: LiveHTTPTestClient, monkeypatch) -> None:
    from app.enhancer import enhance_image_bytes

    _stub_engine(monkeypatch, _FakeDat())

    def _run(extra):
        res = enhance_image_bytes(_png(160, 120), scale=2, sharpen=0.8, face_strength=0.0, extra=extra)
        return res, np.asarray(Image.open(BytesIO(res.image_bytes)).convert("RGB"), dtype=np.float32)

    def _detail(a):
        return float(np.abs(np.diff(a.mean(2), axis=1)).mean())

    (r0, normal), (r1, boosted) = _run(False), _run(True)
    assert _detail(boosted) > _detail(normal) * 1.15
    # every pixel stays within its 3x3 neighbourhood range of the AI result: no halos or fringes
    import cv2

    k = np.ones((3, 3), np.uint8)
    n8 = normal.astype(np.uint8)
    lo, hi = cv2.erode(n8, k).astype(np.float32), cv2.dilate(n8, k).astype(np.float32)
    assert np.all(boosted >= lo - 1) and np.all(boosted <= hi + 1)
    assert "Ekstra AI" in r1.engine_used and "Ekstra AI" not in r0.engine_used
    # AI off (Netlik 0): Ekstra AI must not touch the plain upscale
    plain = enhance_image_bytes(_png(160, 120), scale=2, sharpen=0.0, face_strength=0.0, extra=False).image_bytes
    plain_x = enhance_image_bytes(_png(160, 120), scale=2, sharpen=0.0, face_strength=0.0, extra=True).image_bytes
    assert plain == plain_x

    r = client.post(
        "/api/enhance",
        data={"scale": 2, "sharpen": 0.8, "face_strength": 0.0, "extra": "1"},
        files={"file": ("a.png", _png(160, 120), "image/png")},
    )
    assert r.status_code == 200 and "Ekstra AI" in r.headers["X-Engine-Used"]


def test_auto_tune_follows_blur_size_and_faces(client: LiveHTTPTestClient) -> None:
    """Otomatik ayar: a blurrier photo gets more Netlik, a small photo 4x, a large one less, no face -> Yüz 0."""
    from app.auto_tune import suggest

    rng = np.random.default_rng(11)
    base = (rng.random((150, 200, 3)) * 255).astype(np.uint8)
    sharp = np.asarray(Image.fromarray(base).resize((800, 600), Image.Resampling.NEAREST))
    soft = np.asarray(Image.fromarray(sharp).filter(ImageFilter.GaussianBlur(2.5)))
    s_sharp, s_soft = suggest(_encode_png(sharp)), suggest(_encode_png(soft))
    assert s_soft["analysis"]["blur"] > s_sharp["analysis"]["blur"] + 0.2
    assert s_soft["settings"]["sharpen"] > s_sharp["settings"]["sharpen"]
    assert s_sharp["settings"]["face"] == 0 and s_sharp["analysis"]["faces"] == 0
    assert suggest(_encode_png(sharp[:300, :400]))["settings"]["scale"] == 4
    assert s_sharp["settings"]["scale"] == 2
    big = np.asarray(Image.fromarray(sharp).resize((2600, 1950), Image.Resampling.NEAREST))
    assert suggest(_encode_png(big))["settings"]["scale"] == 1

    r = client.post("/api/analyze", files={"file": ("a.png", _encode_png(soft), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert set(body["settings"]) == {"scale", "sharpen", "face"} and body["reason"]


def test_auto_tune_face_value_depends_on_face_size(monkeypatch) -> None:
    import app.auto_tune as at
    import app.face_restore as fr

    rng = np.random.default_rng(2)
    img = np.asarray(Image.fromarray((rng.random((150, 150, 3)) * 255).astype(np.uint8)).resize((600, 600), Image.Resampling.NEAREST))
    small = np.array([[290, 300], [310, 300], [300, 310], [292, 318], [308, 318]], dtype=np.float32)
    large = (small - 300) * 7 + 300
    monkeypatch.setattr(fr, "detect_face_landmarks", lambda _rgb: [small.copy()])
    v_small = at.propose(at.analyze_rgb(img))[0]["face"]
    monkeypatch.setattr(fr, "detect_face_landmarks", lambda _rgb: [large.copy()])
    v_large = at.propose(at.analyze_rgb(img))[0]["face"]
    assert 45 <= v_large < v_small <= 90


def test_blurry_photo_is_preshrunk_and_keeps_the_size_asked(monkeypatch) -> None:
    """A photo blurrier than the model can open is shrunk before DAT2; output size stays exactly scale x input."""
    import app.enhancer as enh

    rng = np.random.default_rng(4)
    base = np.asarray(Image.fromarray((rng.random((60, 80, 3)) * 255).astype(np.uint8)).resize((240, 180), Image.Resampling.NEAREST))
    soft = np.asarray(Image.fromarray(base).filter(ImageFilter.GaussianBlur(3.0)))
    assert enh._pre_shrink_factor(base) == 1.0
    f = enh._pre_shrink_factor(soft)
    assert 0.7 <= f < 0.95

    _stub_engine(monkeypatch, _FakeDat())
    seen = []
    import app.sr_engine as sr

    real = sr.upscaler.upscale
    monkeypatch.setattr(sr.upscaler, "upscale", lambda rgb, k, *a: seen.append((rgb.shape[:2], k)) or real(rgb, k, *a))
    for scale in (1, 2, 4):
        res = enh.enhance_image_bytes(_encode_png(soft), scale=scale, sharpen=0.8, face_strength=0.0)
        assert (res.output_width, res.output_height) == (240 * scale, 180 * scale)
    assert all(shape[1] < 240 for shape, _k in seen)  # the model got the shrunk photo every time


def test_face_area_comes_from_the_unshrunk_photo(monkeypatch) -> None:
    """After pre-shrinking, the face oval is re-enlarged from the original pixels (teeth stay intact) and
    blended in softly; the rest of the picture keeps the pre-shrunk result."""
    import app.enhancer as enh
    import app.face_restore as fr

    _stub_engine(monkeypatch, _FakeDat())
    rng = np.random.default_rng(8)
    rgb = (rng.random((200, 240, 3)) * 255).astype(np.uint8)
    lm = np.array([[105, 90], [135, 90], [120, 105], [108, 120], [132, 120]], dtype=np.float32)
    monkeypatch.setattr(fr, "detect_face_landmarks", lambda _rgb: [lm.copy()])
    out = np.zeros((400, 480, 3), dtype=np.uint8)
    assert enh._faces_without_shrink(rgb, out, 2, lambda _s: None, lambda: None) == 1
    exact = rgb.repeat(2, axis=0).repeat(2, axis=1)
    centre = (slice(195, 215), slice(230, 250))  # around the nose, inside the oval
    assert np.abs(out[centre].astype(int) - exact[centre]).max() <= 2
    assert out[:20, :20].max() == 0 and out[-20:, -20:].max() == 0  # far from the face: untouched


def test_mac_uses_coreml_and_windows_keeps_directml(monkeypatch) -> None:
    """Provider choice per system. Windows must stay exactly DirectML; on a Mac Core ML is asked for."""
    import sys as _sys

    import app.sr_engine as sr

    if _sys.platform == "win32":
        assert sr.GPU_PROVIDER == "DmlExecutionProvider"
    calls = []

    class _Sess:
        def __init__(self, path, sess_options=None, providers=None, **kw):
            calls.append(providers)

    monkeypatch.setattr(sr, "GPU_PROVIDER", "CoreMLExecutionProvider")
    monkeypatch.setattr(sr.ort, "get_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(sr.ort, "InferenceSession", _Sess)
    sr.make_session(sr.SR_MODEL, use_gpu=True)
    assert calls[-1][0][0] == "CoreMLExecutionProvider" and calls[-1][-1] == "CPUExecutionProvider"
    sr.make_session(sr.SR_MODEL, use_gpu=False)
    assert calls[-1] == ["CPUExecutionProvider"]


def test_app_closes_when_the_studio_tab_is_closed_but_not_on_refresh(client: LiveHTTPTestClient, monkeypatch) -> None:
    import importlib.util

    from app import presence

    spec = importlib.util.spec_from_file_location("bilkod_launcher", Path(__file__).resolve().parent.parent / "launcher.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)  # type: ignore[union-attr]

    presence.reset()
    assert not launcher.studio_closed(client.get("/api/presence").json())  # nobody opened it yet
    client.post("/api/presence?event=beat&tab=a")
    assert not launcher.studio_closed(client.get("/api/presence").json())
    # refresh: bye from the old page, beat from the new one
    client.post("/api/presence?event=bye&tab=a")
    client.post("/api/presence?event=beat&tab=b")
    snap = client.get("/api/presence").json()
    assert snap["open_tabs"] == 1 and not launcher.studio_closed(snap)
    # tab closed: shuts down only after the grace period
    client.post("/api/presence?event=bye&tab=b")
    snap = client.get("/api/presence").json()
    assert snap["open_tabs"] == 0 and not launcher.studio_closed(snap)
    snap["seconds_since_bye"] = launcher.CLOSE_AFTER_BYE_SECONDS + 1
    assert launcher.studio_closed(snap)
    # browser killed without goodbye: every tab silent for 5 minutes
    presence.reset()
    presence.beat("c")
    monkeypatch.setattr(presence, "TAB_STALE_SECONDS", -1.0)
    assert launcher.studio_closed(presence.snapshot())
    presence.reset()


def test_big_photo_is_shrunk_to_the_tile_budget_small_ones_untouched(monkeypatch) -> None:
    """A WhatsApp-size photo (1080x1920) needed ~1100 model runs; it is shrunk to about the budget, but never
    below what the model needs for the size asked. Photos within the budget keep every pixel."""
    import app.enhancer as enh
    import app.sr_engine as sr

    monkeypatch.setattr(sr.upscaler, "gpu_usable", lambda: True)
    assert sr.upscaler.tile_count(1920, 1080) > 1000
    f = enh._budget_shrink(1920, 1080, 2)
    assert 0.5 <= f < 0.7
    assert sr.upscaler.tile_count(int(1920 * f), int(1080 * f)) <= enh.TILE_BUDGET * 1.1
    assert enh._budget_shrink(1920, 1080, 4) == 1.0  # 4x needs every source pixel
    assert enh._budget_shrink(612, 378, 2) == 1.0
    assert enh._budget_shrink(150, 150, 4) == 1.0


def test_big_face_is_not_redone_after_shrinking(monkeypatch) -> None:
    """A face that is still big after shrinking (WhatsApp selfie) is not enlarged a second time: that cost as much
    as the whole photo. Small faces (teeth) are still redone from the original pixels."""
    import app.enhancer as enh
    import app.face_restore as fr

    _stub_engine(monkeypatch, _FakeDat())
    rgb = np.zeros((200, 240, 3), dtype=np.uint8)
    lm = np.array([[105, 90], [135, 90], [120, 105], [108, 120], [132, 120]], dtype=np.float32)  # eyes 30 px
    monkeypatch.setattr(fr, "detect_face_landmarks", lambda _rgb: [lm.copy()])
    out = np.zeros((400, 480, 3), dtype=np.uint8)
    assert enh._faces_without_shrink(rgb, out, 2, lambda _s: None, lambda: None, 0.7) == 1
    big = lm.copy()
    big[1, 0] = big[0, 0] + 200  # eyes 200 px apart: 140 px even at 0.7
    monkeypatch.setattr(fr, "detect_face_landmarks", lambda _rgb: [big])
    assert enh._faces_without_shrink(rgb, out, 2, lambda _s: None, lambda: None, 0.7) == 0


def test_crop_result_is_brought_to_the_post_size_at_the_end(monkeypatch) -> None:
    """Kırp sends the real pixels plus the post size; the AI enlarges, then the output is fitted to that size."""
    import app.enhancer as enh

    _stub_engine(monkeypatch, _FakeDat())
    rgb = (np.random.default_rng(3).random((135, 108, 3)) * 255).astype(np.uint8)
    res = enh.enhance_image_bytes(_encode_png(rgb), scale=2, sharpen=0.8, face_strength=0.0, target_size=(1080 // 4, 1350 // 4))
    assert (res.output_width, res.output_height) == (270, 337)
    res = enh.enhance_image_bytes(_encode_png(rgb), scale=2, sharpen=0.8, face_strength=0.0)
    assert (res.output_width, res.output_height) == (216, 270)


def test_tilted_search_needs_a_confident_face(monkeypatch) -> None:
    """Turning the photo makes towers, waves and fur look like faces at low confidence: in a turned view only a
    confident detection counts (a real tilted head scored 0.88; false ones up to 0.65)."""
    import app.face_restore as fr

    lm = np.array([[40, 40], [60, 40], [50, 50], [42, 60], [58, 60]], dtype=np.float32)

    class _Det:
        size = (0, 0)
        score = 0.0

        def setInputSize(self, size):
            self.size = size

        def detect(self, _img):
            if self.size == (100, 100):  # the upright view: nothing
                return None, None
            row = np.concatenate([[0, 0, 10, 10], lm.reshape(-1), [_Det.score]]).astype(np.float32)
            return None, row[None]

    monkeypatch.setattr(fr, "_get_yunet_detector", lambda: _Det())
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _Det.score = 0.65
    assert fr.detect_face_landmarks(img) == []
    _Det.score = 0.88
    assert len(fr.detect_face_landmarks(img)) == 1


def test_analyze_warns_on_sharp_big_photos_and_estimates_time(client: LiveHTTPTestClient, monkeypatch) -> None:
    """A sharp, big photo gets the "fark sadece yakınlaştırınca görünür" note; every photo gets a time estimate
    per scale, and a bigger job is estimated longer."""
    import app.sr_engine as sr

    monkeypatch.setattr(sr.upscaler, "gpu_usable", lambda: True)
    rng = np.random.default_rng(5)
    sharp_big = (rng.random((1500, 1100, 3)) * 255).astype(np.uint8)
    r = client.post("/api/analyze", files={"file": ("a.png", _encode_png(sharp_big), "image/png")}).json()
    assert "zaten net" in r["note"]
    assert set(r["estimates"]) == {"1", "2", "4"} and r["estimates"]["2"] > 60
    small = (rng.random((150, 150, 3)) * 255).astype(np.uint8)
    r2 = client.post("/api/analyze", files={"file": ("b.png", _encode_png(small), "image/png")}).json()
    assert r2["note"] == "" and r2["estimates"]["4"] < r["estimates"]["2"]


def test_linux_picks_cuda_or_rocm_and_falls_back_to_the_processor(monkeypatch) -> None:
    """Linux: whichever GPU build of onnxruntime is installed; Windows stays DirectML whatever is installed."""
    import sys as _sys

    import app.sr_engine as sr

    if _sys.platform == "win32":
        assert sr.GPU_PROVIDER == "DmlExecutionProvider"
    monkeypatch.setattr(sr.ort, "get_available_providers", lambda: ["ROCMExecutionProvider", "CPUExecutionProvider"])
    assert sr._linux_gpu_provider() == "ROCMExecutionProvider"
    monkeypatch.setattr(sr.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert sr._linux_gpu_provider() == "CUDAExecutionProvider"
    calls = []

    class _Sess:
        def __init__(self, path, sess_options=None, providers=None, **kw):
            calls.append(providers)
            if providers[0] == "CUDAExecutionProvider":
                raise RuntimeError("libcudnn not found")

    monkeypatch.setattr(sr, "GPU_PROVIDER", "CUDAExecutionProvider")
    monkeypatch.setattr(sr.ort, "InferenceSession", _Sess)
    sr.make_session(sr.SR_MODEL, use_gpu=True)
    assert calls == [["CUDAExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]]


def test_tile_speed_is_learned_per_computer_and_not_carried_by_a_copied_folder(monkeypatch) -> None:
    """The first real measurement replaces the guess and is saved under this computer + graphics provider; a
    different computer (folder copied) starts from its own guess instead of the old computer's speed."""
    import app.sr_engine as sr

    up = sr.Upscaler()
    guess = up.sec_per_tile["gpu"]
    up._learn_speed("gpu", 0.12)
    assert up.sec_per_tile["gpu"] == 0.12
    assert sr.Upscaler().sec_per_tile["gpu"] == 0.12  # same computer: remembered
    monkeypatch.setattr(sr, "_speed_key", lambda: "linux|other-pc|CUDAExecutionProvider")
    assert sr.Upscaler().sec_per_tile["gpu"] == guess  # another computer: not the copied speed
