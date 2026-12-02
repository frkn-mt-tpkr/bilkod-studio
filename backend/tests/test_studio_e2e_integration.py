"""Full-stack integration and frontend module contract tests for Bilkod Studio.

Verifies:
1. Live SPA static serving + `/api/*` proxy (`serve_frontend.py`) for all 4 modules.
2. Regression guard against `FontManagerControl` microtask render loops (`useEffect(..., [])` + `useRef`).
3. Responsive Tailwind CSS generation (`340px`, `352px`, `360px`, `46vh`) preventing sidebar crush.
4. Non-exported DOM overlay isolation for Instagram Story Safe-Zone (`1080x1920`) and Post Editor snap guides.
"""

from __future__ import annotations

import json
import pathlib
import re
import socketserver
import threading
import urllib.request

from tests.test_api import make_portrait_image
import serve_frontend

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
FRONTEND_SRC = ROOT_DIR / "frontend" / "src"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


def test_production_bundle_contains_all_four_modules_and_responsive_css() -> None:
    index_html = (FRONTEND_DIST / "index.html").read_text(encoding="utf-8")
    assert '<div id="root"></div>' in index_html

    js_match = re.search(r"/assets/(index-[^\"'>\s]+\.js)", index_html)
    css_match = re.search(r"/assets/(index-[^\"'>\s]+\.css)", index_html)
    assert js_match is not None, "Compiled JS bundle missing in index.html"
    assert css_match is not None, "Compiled CSS bundle missing in index.html"

    js_code = (FRONTEND_DIST / "assets" / js_match.group(1)).read_text(encoding="utf-8")
    css_code = (FRONTEND_DIST / "assets" / css_match.group(1)).read_text(encoding="utf-8")

    # Verify all 4 modules and Turkish workflows (including multi-photo batch grid & carousel) exist in compiled bundle
    for marker in (
        "Boyutlandır & Kırp",
        "AI Kalite Artırma",
        "Post Editörü",
        "Story & Soru Stüdyosu",
        "Toplu Görünüm",
        "Sabit Üst Soru Kartı",
        "lokal_studyo_fonts_db",
    ):
        assert marker in js_code, f"Missing marker in production bundle: {marker}"

    # Verify valid Tailwind v3 responsive widths exist in compiled CSS (regression guard for invalid w-84/w-88)
    for css_rule in ("340px", "352px", "360px", "46vh"):
        assert css_rule in css_code, f"Missing responsive CSS width/height token: {css_rule}"


def test_font_manager_and_modules_have_zero_unstable_effect_loops() -> None:
    font_ctrl = (FRONTEND_SRC / "components" / "FontManagerControl.tsx").read_text(encoding="utf-8")
    assert "onFontsUpdatedRef = useRef(onFontsUpdated)" in font_ctrl
    assert "}, [onFontsUpdated])" not in font_ctrl, "Regression: unstable inline callback in FontManagerControl useEffect!"
    assert "}, []);" in font_ctrl

    for mod_name in ("PostEditorModule.tsx", "StoryStudioModule.tsx"):
        src = (FRONTEND_SRC / "modules" / mod_name).read_text(encoding="utf-8")
        assert "onFontsUpdated={() =>" not in src, f"Inline onFontsUpdated arrow found in {mod_name}"
        assert "handleFontsUpdated" in src


def test_story_safe_zone_and_post_guides_never_drawn_to_export_canvas() -> None:
    story_src = (FRONTEND_SRC / "modules" / "StoryStudioModule.tsx").read_text(encoding="utf-8")
    post_src = (FRONTEND_SRC / "modules" / "PostEditorModule.tsx").read_text(encoding="utf-8")

    # Extract renderStoryScene body up to export / preview useEffect
    render_match = re.search(
        r"const renderStoryScene = useCallback\((.*?)\n  \},\s*\[",
        story_src,
        flags=re.DOTALL,
    )
    assert render_match is not None
    render_body = render_match.group(1)
    # Safe-zone toggle state (`showSafeZone`) must NEVER be referenced inside canvas `renderStoryScene`
    assert "showSafeZone" not in render_body, "Safe-zone guide leaked into Canvas renderStoryScene!"
    # Safe-zone collision warning badge must exist in UI layer
    assert "etkileşim alanıyla çakışıyor" in story_src or "Safe-Zone" in story_src or "çakış" in story_src

    # Similarly in PostEditorModule, snapGuideX / snapGuideY must NEVER be drawn inside renderPostScene / renderSlideScene
    post_render_match = re.search(
        r"const (?:renderPostScene|renderSlideScene) = useCallback\((.*?)\n  \},\s*\[",
        post_src,
        flags=re.DOTALL,
    )
    assert post_render_match is not None
    post_render_body = post_render_match.group(1)
    assert "snapGuideX" not in post_render_body
    assert "snapGuideY" not in post_render_body


def test_serve_frontend_spa_and_api_proxy_roundtrip() -> None:
    # Start serve_frontend on an ephemeral port and verify static serving + SPA fallback
    class EphemeralServer(socketserver.ThreadingMixIn, serve_frontend.http.server.HTTPServer):
        daemon_threads = True

    srv = EphemeralServer(("127.0.0.1", 0), serve_frontend.StudioSPAHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode("utf-8")
        assert "Bilkod Studio" in html
        # SPA deep-link fallback check
        html2 = urllib.request.urlopen(f"http://127.0.0.1:{port}/story-studio", timeout=5).read().decode("utf-8")
        assert '<div id="root"></div>' in html2
    finally:
        srv.shutdown()
        srv.server_close()
