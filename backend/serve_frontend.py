"""Lightweight low-memory SPA server for `frontend/dist` on port 5173 with `/api/*` proxy to `127.0.0.1:8000`.

Uses <10 MB RAM instead of spawning Node + Vite + esbuild (~350 MB commit charge),
ideal for laptops with tight Windows commit limits and 2GB GPUs.
"""

from __future__ import annotations

import http.server
import json
import pathlib
import shutil
import socket
import socketserver
import urllib.error
import urllib.request

DIST_DIR = pathlib.Path(__file__).resolve().parent.parent / "frontend" / "dist"
BACKEND_ORIGIN = "http://127.0.0.1:8000"
# No practical limit: a big photo on a slow PC may take an hour (cutting it off restarted it forever)
PROXY_TIMEOUT_SEC = 6 * 60 * 60
STREAM_CHUNK_BYTES = 65536
_CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class StudioSPAHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIST_DIR), **kwargs)

    def log_message(self, fmt: str, *args) -> None:  # noqa: A002
        return

    def copyfile(self, source, outputfile) -> None:
        try:
            shutil.copyfileobj(source, outputfile, length=STREAM_CHUNK_BYTES)
        except _CLIENT_DISCONNECT_ERRORS:
            pass

    def _proxy_api(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 0:
                body: bytes | None = self.rfile.read(length)
            elif self.command in ("POST", "PUT", "PATCH"):
                body = b""
            else:
                body = None
        except _CLIENT_DISCONNECT_ERRORS:
            return

        req = urllib.request.Request(
            f"{BACKEND_ORIGIN}{self.path}",
            data=body,
            method=self.command,
        )
        for key, val in self.headers.items():
            if key.lower() not in ("host", "connection", "transfer-encoding"):
                req.add_header(key, val)

        try:
            with urllib.request.urlopen(req, timeout=PROXY_TIMEOUT_SEC) as resp:
                self.send_response(resp.status)
                for key, val in resp.headers.items():
                    if key.lower() not in ("transfer-encoding", "connection"):
                        self.send_header(key, val)
                self.end_headers()
                shutil.copyfileobj(resp, self.wfile, length=STREAM_CHUNK_BYTES)
        except urllib.error.HTTPError as exc:
            try:
                self.send_response(exc.code)
                for key, val in exc.headers.items():
                    if key.lower() not in ("transfer-encoding", "connection"):
                        self.send_header(key, val)
                self.end_headers()
                shutil.copyfileobj(exc, self.wfile, length=STREAM_CHUNK_BYTES)
            except _CLIENT_DISCONNECT_ERRORS:
                pass
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
        except _CLIENT_DISCONNECT_ERRORS:
            return
        except Exception as exc:
            try:
                msg = json.dumps({"detail": f"Backend proxy error: {exc}"}, ensure_ascii=False).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
            except _CLIENT_DISCONNECT_ERRORS:
                pass

    def do_OPTIONS(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy_api()
            return
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy_api()
            return
        clean = self.path.split("?", 1)[0].split("#", 1)[0]
        candidate = DIST_DIR / clean.lstrip("/")
        if clean != "/" and not candidate.exists():
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy_api()
            return
        self.send_error(404)


class DualStackHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except OSError:
            pass
        super().server_bind()


def main(port: int = 5173) -> None:
    try:
        server: http.server.HTTPServer = DualStackHTTPServer(("::", port), StudioSPAHandler)
    except OSError:
        class IPv4Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        server = IPv4Server(("0.0.0.0", port), StudioSPAHandler)

    print(f"Bilkod Studio arayuzu hazir: http://localhost:{port} (ve http://127.0.0.1:{port})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
