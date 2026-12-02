"""Bilkod Studio — Görsel İşleme ve Doğal Kalite Artırma API Sunucusu (`127.0.0.1:8000`).

Tam API Sözleşmesi:
- `GET /api/health`
- `POST /api/smart-crop`
- `POST /api/enhance`

Birincil çalışma zamanı olarak FastAPI + Uvicorn kullanır; çevrimdışı/kısıtlı ortamlarda FastAPI henüz
kurulmamışsa birebir aynı uç noktaları, CORS başlıklarını ve threadpool mimarisini sağlayan `aiohttp.web`
sunucusuna otomatik geçiş yapar.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Optional

# Ensure `python backend/app/main.py` works from project root or `backend/`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app.enhancer import enhance_image_bytes  # type: ignore
    from app.image_io import HAS_HEIF, convert_image_bytes  # type: ignore
    from app.jobs import EnhanceCancelledError, job_registry  # type: ignore
    from app.model_manager import HAS_ORT, onnx_manager  # type: ignore
    from app.smart_crop import compute_smart_crop_bytes  # type: ignore
    from app.vision_ops import HAS_CV2  # type: ignore
else:
    from .enhancer import enhance_image_bytes, enhance_image_bytes_patient
    from .image_io import HAS_HEIF, convert_image_bytes
    from .jobs import EnhanceCancelledError, job_registry
    from .model_manager import HAS_ORT, onnx_manager
    from .smart_crop import compute_smart_crop_bytes
    from .vision_ops import HAS_CV2


EXPOSED_HEADERS = [
    "X-Engine-Used",
    "X-Output-Width",
    "X-Output-Height",
    "X-Faces-Protected",
    "X-Process-Ms",
    "X-Artificial",
    "X-Quality-Note",
]
EXPOSED_HEADERS_CSV = ", ".join(EXPOSED_HEADERS)

MAX_UPLOAD_BYTES = 55 * 1024 * 1024  # 55 MB


def _parse_bool(val: object, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "on", "evet"):
        return True
    if s in ("false", "0", "no", "off", "hayir", "hayır"):
        return False
    return default


def get_health_payload() -> dict:
    """Build `/api/health` diagnostic response."""
    models = onnx_manager.list_loaded_or_available_models()
    has_onnx_weights = any(m.endswith(".onnx") for m in models)
    if HAS_ORT and has_onnx_weights:
        engine = "onnx-tiled+opencv-hybrid" if HAS_CV2 else "onnx-tiled+numpy-hybrid"
    elif HAS_CV2:
        engine = "opencv-guided-pyramid-lanczos4"
    else:
        engine = "numpy-guided-pyramid-lanczos4"

    return {
        "status": "ok",
        "engine": engine,
        "models_loaded": models,
        "heic_supported": HAS_HEIF,
        "offline_ready": True,
    }


def _quality_headers(raw_bytes: bytes, res) -> dict[str, str]:
    """Post-enhance 'does it look artificial?' check (mini-AI), sent as URL-encoded headers."""
    try:
        from urllib.parse import quote

        from .auto_tune import quality_check
        from .image_io import decode_image

        qc = quality_check(decode_image(raw_bytes).rgb, decode_image(res.image_bytes).rgb)
        note = " ".join(x for x in (getattr(res, "warning", ""), qc["note"]) if x)
        return {"X-Artificial": "1" if qc["artificial"] else "0", "X-Quality-Note": quote(note)}
    except Exception:
        warn = getattr(res, "warning", "")
        return {"X-Quality-Note": quote(warn)} if warn else {}


def _build_enhance_headers(res) -> dict[str, str]:
    return {
        "X-Engine-Used": str(res.engine_used),
        "X-Output-Width": str(res.output_width),
        "X-Output-Height": str(res.output_height),
        "X-Faces-Protected": str(res.faces_protected),
        "X-Process-Ms": str(res.process_ms),
    }


try:
    from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile  # type: ignore
    from fastapi.middleware.cors import CORSMiddleware  # type: ignore
    from fastapi.responses import JSONResponse  # type: ignore

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


async def _extract_cancel_job_id_fastapi(request: "Request", query_job_id: str = "") -> str:
    jid = (query_job_id or "").strip()
    if jid:
        return jid
    ctype = (request.headers.get("content-type") or "").lower()
    if "application/json" in ctype:
        try:
            body = await request.json()
            if isinstance(body, dict) and body.get("job_id"):
                return str(body["job_id"]).strip()
        except Exception:
            pass
    elif "form" in ctype:
        try:
            form = await request.form()
            if form.get("job_id"):
                return str(form.get("job_id")).strip()
        except Exception:
            pass
    else:
        # Try JSON body even if Content-Type header was omitted
        try:
            raw = await request.body()
            if raw:
                import json

                parsed = json.loads(raw.decode("utf-8", "ignore"))
                if isinstance(parsed, dict) and parsed.get("job_id"):
                    return str(parsed["job_id"]).strip()
        except Exception:
            pass
    return ""


if HAS_FASTAPI:
    app = FastAPI(
        title="Bilkod Studio Görüntü İşleme Servisi",
        version="1.0.0",
        description="Tamamen yerel çalışan doğal kalite artırma ve akıllı kırpma API servisi.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=EXPOSED_HEADERS,
    )

    @app.get("/api/health")
    async def api_health() -> dict:
        return get_health_payload()

    @app.post("/api/analyze")
    async def api_analyze(file: UploadFile = File(...)) -> dict:
        from .auto_tune import suggest

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Görsel dosyası boş.")
        try:
            return await asyncio.to_thread(suggest, raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/analyze-feedback")
    async def api_analyze_feedback(request: Request) -> dict:
        from .auto_tune import record_choice

        body = await request.json()
        n = record_choice(body.get("features") or {}, body.get("suggested") or {}, body.get("chosen") or {})
        return {"ok": True, "history": n}

    @app.post("/api/smart-crop")
    async def api_smart_crop(
        file: UploadFile = File(...),
        target_width: int = Form(...),
        target_height: int = Form(...),
    ) -> dict:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Görsel dosyası boş.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Görsel boyutu çok büyük (maksimum 55 MB).")
        try:
            return await asyncio.to_thread(
                compute_smart_crop_bytes,
                raw_bytes=raw_bytes,
                target_width=target_width,
                target_height=target_height,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/enhance-progress")
    async def api_enhance_progress(job_id: str = Query("")) -> dict:
        return job_registry.get((job_id or "").strip())

    @app.post("/api/enhance-cancel")
    async def api_enhance_cancel(request: Request, job_id: str = Query("")) -> dict:
        target_id = await _extract_cancel_job_id_fastapi(request, query_job_id=job_id)
        if target_id:
            job_registry.cancel(target_id)
        return {"ok": True}

    @app.post("/api/enhance")
    async def api_enhance(
        file: UploadFile = File(...),
        scale: int = Form(2),
        mode: str = Form("natural"),
        denoise: float = Form(0.35),
        sharpen: float = Form(0.30),
        naturalness: float = Form(0.75),
        face_protect: bool = Form(True),
        output_format: str = Form("png"),
        jpeg_quality: int = Form(92),
        job_id: str = Form(""),
    ) -> Response:
        clean_job_id = (job_id or "").strip()[:128]
        if clean_job_id:
            job_registry.register(clean_job_id)

        raw_bytes = await file.read()
        if not raw_bytes:
            if clean_job_id:
                job_registry.update(clean_job_id, status="error", stage="Görsel dosyası boş.")
            raise HTTPException(status_code=400, detail="Görsel dosyası boş.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            if clean_job_id:
                job_registry.update(clean_job_id, status="error", stage="Görsel boyutu çok büyük.")
            raise HTTPException(status_code=413, detail="Görsel boyutu çok büyük (maksimum 55 MB).")
        try:
            result = await asyncio.to_thread(
                enhance_image_bytes_patient,
                raw_bytes=raw_bytes,
                scale=scale,
                mode=mode,
                denoise=denoise,
                sharpen=sharpen,
                naturalness=naturalness,
                face_protect=face_protect,
                output_format=output_format,
                jpeg_quality=jpeg_quality,
                job_id=clean_job_id,
            )
        except EnhanceCancelledError:
            return JSONResponse(
                content={"detail": "İşlem kullanıcı tarafından iptal edildi."},
                status_code=499,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except MemoryError as exc:
            raise HTTPException(
                status_code=503,
                detail="Sistem belleği bu çözünürlük için yetersiz kaldı. Lütfen daha düşük bir ölçek (2x) deneyin.",
            ) from exc

        return Response(
            content=result.image_bytes,
            media_type=result.media_type,
            headers={**_build_enhance_headers(result), **(await asyncio.to_thread(_quality_headers, raw_bytes, result))},
        )

    @app.post("/api/convert-heic")
    async def api_convert_heic(
        file: UploadFile = File(...),
        output_format: str = Form("png"),
        jpeg_quality: int = Form(95),
    ) -> Response:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Görsel dosyası boş.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Görsel boyutu çok büyük (maksimum 55 MB).")
        try:
            res = await asyncio.to_thread(
                convert_image_bytes,
                raw_bytes=raw_bytes,
                output_format=output_format,
                jpeg_quality=jpeg_quality,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return Response(
            content=res.image_bytes,
            media_type=res.media_type,
            headers={
                "X-Engine-Used": "pillow-heif-srgb" if HAS_HEIF else "pillow-srgb",
                "X-Output-Width": str(res.output_width),
                "X-Output-Height": str(res.output_height),
                "X-Faces-Protected": "0",
                "X-Process-Ms": str(res.process_ms),
            },
        )


def create_aiohttp_app():
    """
    Create spec-identical `aiohttp.web.Application` fallback when `fastapi` is not installed.
    Supports streaming multipart uploads, threadpool execution, and wide CORS + Exposed Headers.
    """
    from aiohttp import web

    CORS_HEADERS = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "*",
        "Access-Control-Expose-Headers": EXPOSED_HEADERS_CSV,
    }

    @web.middleware
    async def cors_middleware(request: web.Request, handler):
        if request.method == "OPTIONS":
            return web.Response(status=204, headers=CORS_HEADERS)
        try:
            response = await handler(request)
        except web.HTTPException as exc:
            exc.headers.update(CORS_HEADERS)
            raise
        except Exception as exc:
            resp = web.json_response({"detail": f"Sunucu hatası: {exc}"}, status=500)
            resp.headers.update(CORS_HEADERS)
            return resp
        response.headers.update(CORS_HEADERS)
        return response

    async def _read_multipart_form(request: web.Request) -> tuple[Optional[bytes], dict[str, str]]:
        content_type = request.headers.get("Content-Type", "")
        if "multipart/" not in content_type.lower():
            raise ValueError("İstek multipart/form-data formatında olmalıdır.")

        reader = await request.multipart()
        file_bytes: Optional[bytes] = None
        fields: dict[str, str] = {}

        while True:
            part = await reader.next()
            if part is None:
                break
            name = part.name or ""
            if name == "file" or part.filename is not None:
                chunks = bytearray()
                while True:
                    chunk = await part.read_chunk(65536)
                    if not chunk:
                        break
                    chunks.extend(chunk)
                    if len(chunks) > MAX_UPLOAD_BYTES:
                        raise OverflowError("Görsel boyutu çok büyük (maksimum 55 MB).")
                if name == "file" or file_bytes is None:
                    file_bytes = bytes(chunks)
            else:
                text_val = (await part.text()).strip()
                fields[name] = text_val

        return file_bytes, fields

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(get_health_payload())

    async def handle_smart_crop(request: web.Request) -> web.Response:
        try:
            raw_bytes, fields = await _read_multipart_form(request)
        except OverflowError as exc:
            return web.json_response({"detail": str(exc)}, status=413)
        except Exception as exc:
            return web.json_response({"detail": f"Form verisi okunamadı: {exc}"}, status=400)

        if not raw_bytes:
            return web.json_response({"detail": "Görsel dosyası ('file') gönderilmedi veya boş."}, status=400)

        tw_raw = fields.get("target_width") or request.query.get("target_width")
        th_raw = fields.get("target_height") or request.query.get("target_height")
        if tw_raw is None or th_raw is None:
            return web.json_response(
                {"detail": "'target_width' ve 'target_height' alanları zorunludur."},
                status=422,
            )
        try:
            target_width = int(tw_raw)
            target_height = int(th_raw)
        except ValueError:
            return web.json_response({"detail": "Hedef boyutlar tam sayı olmalıdır."}, status=422)

        try:
            payload = await asyncio.to_thread(
                compute_smart_crop_bytes,
                raw_bytes=raw_bytes,
                target_width=target_width,
                target_height=target_height,
            )
            return web.json_response(payload)
        except ValueError as exc:
            return web.json_response({"detail": str(exc)}, status=400)

    async def handle_enhance_progress(request: web.Request) -> web.Response:
        jid = (request.query.get("job_id") or "").strip()
        return web.json_response(job_registry.get(jid))

    async def handle_enhance_cancel(request: web.Request) -> web.Response:
        jid = (request.query.get("job_id") or "").strip()
        if not jid:
            ctype = (request.headers.get("Content-Type") or "").lower()
            if "application/json" in ctype:
                try:
                    data = await request.json()
                    if isinstance(data, dict) and data.get("job_id"):
                        jid = str(data["job_id"]).strip()
                except Exception:
                    pass
            elif "multipart/" in ctype:
                try:
                    _, fields = await _read_multipart_form(request)
                    jid = str(fields.get("job_id") or "").strip()
                except Exception:
                    pass
            elif "application/x-www-form-urlencoded" in ctype:
                try:
                    post_data = await request.post()
                    jid = str(post_data.get("job_id") or "").strip()
                except Exception:
                    pass
            else:
                try:
                    raw = await request.read()
                    if raw:
                        import json

                        parsed = json.loads(raw.decode("utf-8", "ignore"))
                        if isinstance(parsed, dict) and parsed.get("job_id"):
                            jid = str(parsed["job_id"]).strip()
                except Exception:
                    pass
        if jid:
            job_registry.cancel(jid)
        return web.json_response({"ok": True})

    async def handle_enhance(request: web.Request) -> web.Response:
        try:
            raw_bytes, fields = await _read_multipart_form(request)
        except OverflowError as exc:
            return web.json_response({"detail": str(exc)}, status=413)
        except Exception as exc:
            return web.json_response({"detail": f"Form verisi okunamadı: {exc}"}, status=400)

        clean_job_id = str(fields.get("job_id") or request.query.get("job_id") or "").strip()[:128]
        if clean_job_id:
            job_registry.register(clean_job_id)

        if not raw_bytes:
            if clean_job_id:
                job_registry.update(clean_job_id, status="error", stage="Görsel dosyası boş.")
            return web.json_response({"detail": "Görsel dosyası ('file') gönderilmedi veya boş."}, status=400)

        try:
            scale = int(fields.get("scale", "2"))
            mode = str(fields.get("mode", "natural"))
            denoise = float(fields.get("denoise", "0.35"))
            sharpen = float(fields.get("sharpen", "0.30"))
            naturalness = float(fields.get("naturalness", "0.75"))
            face_protect = _parse_bool(fields.get("face_protect"), default=True)
            output_format = str(fields.get("output_format", "png"))
            jpeg_quality = int(float(fields.get("jpeg_quality", "92")))
        except ValueError as exc:
            if clean_job_id:
                job_registry.update(clean_job_id, status="error", stage=f"Geçersiz parametre tipi: {exc}")
            return web.json_response({"detail": f"Geçersiz parametre tipi: {exc}"}, status=422)

        try:
            result = await asyncio.to_thread(
                enhance_image_bytes_patient,
                raw_bytes=raw_bytes,
                scale=scale,
                mode=mode,
                denoise=denoise,
                sharpen=sharpen,
                naturalness=naturalness,
                face_protect=face_protect,
                output_format=output_format,
                jpeg_quality=jpeg_quality,
                job_id=clean_job_id,
            )
        except EnhanceCancelledError:
            return web.json_response({"detail": "İşlem kullanıcı tarafından iptal edildi."}, status=499)
        except ValueError as exc:
            return web.json_response({"detail": str(exc)}, status=400)
        except MemoryError:
            return web.json_response(
                {"detail": "Sistem belleği bu çözünürlük için yetersiz kaldı. Lütfen daha düşük bir ölçek (2x) deneyin."},
                status=503,
            )

        return web.Response(
            body=result.image_bytes,
            content_type=result.media_type,
            headers={**_build_enhance_headers(result), **(await asyncio.to_thread(_quality_headers, raw_bytes, result))},
        )

    async def handle_convert_heic(request: web.Request) -> web.Response:
        try:
            raw_bytes, fields = await _read_multipart_form(request)
        except OverflowError as exc:
            return web.json_response({"detail": str(exc)}, status=413)
        except Exception as exc:
            return web.json_response({"detail": f"Form verisi okunamadı: {exc}"}, status=400)

        if not raw_bytes:
            return web.json_response({"detail": "Görsel dosyası ('file') gönderilmedi veya boş."}, status=400)

        output_format = str(fields.get("output_format", "png"))
        try:
            jpeg_quality = int(float(fields.get("jpeg_quality", "95")))
        except ValueError as exc:
            return web.json_response({"detail": f"Geçersiz kalite değeri: {exc}"}, status=422)

        try:
            res = await asyncio.to_thread(
                convert_image_bytes,
                raw_bytes=raw_bytes,
                output_format=output_format,
                jpeg_quality=jpeg_quality,
            )
        except ValueError as exc:
            return web.json_response({"detail": str(exc)}, status=400)

        return web.Response(
            body=res.image_bytes,
            content_type=res.media_type,
            headers={
                "X-Engine-Used": "pillow-heif-srgb" if HAS_HEIF else "pillow-srgb",
                "X-Output-Width": str(res.output_width),
                "X-Output-Height": str(res.output_height),
                "X-Faces-Protected": "0",
                "X-Process-Ms": str(res.process_ms),
            },
        )

    async def handle_options(_request: web.Request) -> web.Response:
        return web.Response(status=204)

    aio_app = web.Application(middlewares=[cors_middleware], client_max_size=MAX_UPLOAD_BYTES + 2 * 1024 * 1024)
    aio_app.router.add_get("/api/health", handle_health)
    aio_app.router.add_get("/api/enhance-progress", handle_enhance_progress)
    aio_app.router.add_post("/api/enhance-cancel", handle_enhance_cancel)
    aio_app.router.add_post("/api/smart-crop", handle_smart_crop)
    aio_app.router.add_post("/api/enhance", handle_enhance)

    async def handle_analyze(request: web.Request) -> web.Response:
        from .auto_tune import suggest

        raw, _fields = await _read_multipart_form(request)
        if not raw:
            return web.json_response({"detail": "Görsel dosyası boş."}, status=400)
        try:
            return web.json_response(await asyncio.to_thread(suggest, raw))
        except ValueError as exc:
            return web.json_response({"detail": str(exc)}, status=400)

    async def handle_analyze_feedback(request: web.Request) -> web.Response:
        from .auto_tune import record_choice

        body = await request.json()
        n = record_choice(body.get("features") or {}, body.get("suggested") or {}, body.get("chosen") or {})
        return web.json_response({"ok": True, "history": n})

    aio_app.router.add_post("/api/analyze", handle_analyze)
    aio_app.router.add_post("/api/analyze-feedback", handle_analyze_feedback)
    aio_app.router.add_post("/api/convert-heic", handle_convert_heic)
    aio_app.router.add_route("OPTIONS", "/{tail:.*}", handle_options)
    return aio_app


if not HAS_FASTAPI:
    app = create_aiohttp_app()


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start local API server on `127.0.0.1:8000` using Uvicorn (if installed) or aiohttp.web."""
    if HAS_FASTAPI:
        try:
            import uvicorn  # type: ignore

            uvicorn.run(app, host=host, port=port, log_level="info")
            return
        except ImportError:
            pass

    from aiohttp import web

    aio_app = app if not HAS_FASTAPI else create_aiohttp_app()
    print(f"[Bilkod Studio Backend] http://{host}:{port} üzerinde çalışıyor...")
    web.run_app(aio_app, host=host, port=port)


if __name__ == "__main__":
    bind_host = os.environ.get("HOST", "127.0.0.1")
    bind_port = int(os.environ.get("PORT", "8000"))
    run_server(host=bind_host, port=bind_port)
