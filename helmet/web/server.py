"""Helmet review dashboard: FastAPI app with login, review, export, cameras, alerts and live preview."""

import argparse
from types import SimpleNamespace
import json
import logging
import os
from pathlib import Path
import queue
import socket
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

from helmet import auth
from helmet.events import (
    STORAGE, clean_expired_events, record_audit,
)

from helmet.web.security import (
    DEFAULT_PORT, SESSION_COOKIE, HostOriginMiddleware, _is_loopback, code_version,
)
from helmet.web import routes_admin, routes_events, routes_live, routes_pages


class DashboardServer:
    def __init__(self, host=None, port=DEFAULT_PORT, storage=STORAGE, accept_video=False, accept_frames=False,
                 require_auth=None, allowed_hosts=None, tls_cert=None, tls_key=None):
        host = host or os.environ.get("HELMET_HOST", "127.0.0.1")
        self.host = host
        self.storage = Path(storage)
        self.require_auth = (os.environ.get("HELMET_AUTH", "1") != "0") if require_auth is None else require_auth
        if not _is_loopback(host) and not self.require_auth:
            raise ValueError("Refusing to listen beyond this computer without login (set HELMET_AUTH=1)")
        extra_hosts = allowed_hosts if allowed_hosts is not None else os.environ.get("HELMET_ALLOWED_HOSTS", "")
        self.extra_hosts = {item.strip().lower() for item in (extra_hosts.split(",") if isinstance(extra_hosts, str)
                                                             else extra_hosts) if item.strip()}
        self.frame_lock = threading.Lock()
        self.frames = {}
        self.metrics = {}
        self.detections = {}
        self.camera_status = {}
        self.status = ("Waiting for browser camera permission." if accept_frames
                       else "Saved-event review only. Camera detector is not running.")
        self.accept_video = accept_video
        self.video_queue = queue.Queue(maxsize=1)
        self.frame_queue = queue.Queue(maxsize=1)
        self.accept_frames = accept_frames
        self.restart_detector = threading.Event()
        self.cancel_video = threading.Event()
        self.detector_managed = False
        self.alerts = None
        self.video = {"state": "idle", "frames": 0, "total": 0, "error": ""}
        self.cleanup_after = time.monotonic() + 3600
        self.version = code_version()
        self.login_failures = {}
        self.setup_lock = threading.Lock()
        self.stopping = threading.Event()

        self.socket = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.socket.bind((host, port))
        except OSError:
            self.socket.close()
            raise
        self.socket.listen(128)
        self.port = self.socket.getsockname()[1]
        self.app = self._build_app()
        tls = {}
        cert, key = tls_cert or os.environ.get("HELMET_TLS_CERT"), tls_key or os.environ.get("HELMET_TLS_KEY")
        if cert and key:
            tls = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
        self.tls_cert = Path(cert) if tls else None
        self.scheme = "https" if tls else "http"
        config = uvicorn.Config(HostOriginMiddleware(self.app, self), log_level="warning", access_log=False,
                                lifespan="off", timeout_graceful_shutdown=1, proxy_headers=False, ws="none", **tls)
        self.uvicorn = uvicorn.Server(config)
        self.thread = threading.Thread(target=self._serve, daemon=True, name="helmet-http")
        self.maintenance = threading.Thread(target=self._maintain, daemon=True, name="helmet-retention")
        if self.require_auth:
            self._bootstrap_admin()

    # ------------------------------------------------------------------ lifecycle

    @property
    def url(self):
        shown = "127.0.0.1" if self.host in {"0.0.0.0", "::"} else self.host
        return f"{self.scheme}://{shown}:{self.port}"

    def allowed_hosts(self):
        hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}"}
        for item in self.extra_hosts:
            if not item.startswith("*."):
                hosts.add(item if ":" in item.rsplit("]", 1)[-1] else f"{item}:{self.port}")
        return hosts

    def host_allowed(self, host):
        """Exact host:port entries, plus opt-in "*.domain" entries for HTTPS tunnels (e.g. *.trycloudflare.com)."""
        if host in self.allowed_hosts():
            return True
        name = host[:-4] if host.endswith(":443") else host
        return ":" not in name and any(item.startswith("*.") and name.endswith(item[1:]) and len(name) > len(item) - 1
                                       for item in self.extra_hosts)

    def _serve(self):
        try:
            self.uvicorn.run(sockets=[self.socket])
        except Exception:
            logging.exception("Dashboard HTTP server stopped")

    def _maintain(self):
        while not self.stopping.wait(60):
            self.cleanup_expired()

    def start(self):
        self.thread.start()
        self.maintenance.start()
        deadline = time.monotonic() + 10
        while not self.uvicorn.started and self.thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        return self

    def close(self):
        self.stopping.set()
        if self.thread.is_alive():
            self.uvicorn.should_exit = True
            self.thread.join(3)
            if self.thread.is_alive():
                self.uvicorn.force_exit = True
                self.thread.join(2)
        self.socket.close()

    def _bootstrap_admin(self):
        username = os.environ.get("HELMET_ADMIN_USER")
        password = os.environ.get("HELMET_ADMIN_PASSWORD")
        if username and password and auth.user_count(self.storage) == 0:
            auth.create_user(self.storage, username, password, "admin")
            record_audit(self.storage, "system", "bootstrap_admin", username)

    def cleanup_expired(self):
        if time.monotonic() < self.cleanup_after:
            return
        self.cleanup_after = time.monotonic() + 3600
        try:
            clean_expired_events(self.storage)
        except Exception:
            logging.exception("Event cleanup failed; it will retry in one hour")

    # ------------------------------------------------------------------ detector interface

    def update_frame(self, frame, source="browser"):
        with self.frame_lock:
            self.frames[source] = frame
            if source in {"browser", "video"}:
                self.frames["live"] = frame

    @property
    def frame(self):
        with self.frame_lock:
            return self.frames.get("live")

    def update_input_frame(self, frame):
        try:
            self.frame_queue.put_nowait(frame)
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

    def next_frame(self, timeout=1):
        try:
            if not timeout:
                return self.frame_queue.get_nowait()
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def update_status(self, status):
        with self.frame_lock:
            self.status = status

    def update_metrics(self, source, values):
        with self.frame_lock:
            self.metrics[source] = values

    def update_detections(self, source, payload):
        with self.frame_lock:
            self.detections[source] = payload

    def update_cameras(self, statuses):
        with self.frame_lock:
            self.camera_status = dict(statuses)

    def update_video(self, state, **values):
        with self.frame_lock:
            self.video.update(state=state, **values)

    def next_video(self):
        try:
            return self.video_queue.get_nowait()
        except queue.Empty:
            return None

    # ------------------------------------------------------------------ HTTP app

    def _build_app(self):
        owner = self
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

        def current_user(request):
            if not owner.require_auth:
                return {"username": "local", "role": "admin"}
            return auth.session_user(owner.storage, request.cookies.get(SESSION_COOKIE))

        def require(request, permission):
            user = current_user(request)
            if not user:
                raise HTTPException(401, "Sign in to continue")
            if not auth.allowed(user, permission):
                raise HTTPException(403, "Your role does not allow this")
            return user

        def audit(user, action, target="", details=None):
            record_audit(owner.storage, user["username"], action, target, details)

        async def read_json(request, limit=4096):
            length = int(request.headers.get("content-length") or 0)
            if not 0 < length <= limit:
                raise HTTPException(400, "invalid request size")
            body = await request.body()
            if len(body) > limit:
                raise HTTPException(400, "invalid request size")
            try:
                data = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise HTTPException(400, "Request body must be JSON") from exc
            if not isinstance(data, dict):
                raise HTTPException(400, "Request body must be a JSON object")
            return data

        def filters(request):
            params = request.query_params
            values = {key: params.get(key) or None for key in ("start", "end", "category", "status", "q", "camera")}
            if params.get("date"):
                values["start"] = values["end"] = params["date"]
            return values

        @app.exception_handler(HTTPException)
        async def http_error(_request, exc):
            return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

        @app.exception_handler(ValueError)
        async def value_error(_request, exc):
            return JSONResponse({"error": str(exc)}, status_code=400)

        @app.exception_handler(FileNotFoundError)
        async def not_found(_request, _exc):
            return JSONResponse({"error": "Not found"}, status_code=404)

        ctx = SimpleNamespace(current_user=current_user, require=require, audit=audit,
                              read_json=read_json, filters=filters)
        for module in (routes_pages, routes_events, routes_live, routes_admin):
            module.register(app, owner, ctx)
        return app


def main():
    parser = argparse.ArgumentParser(description="Run the helmet event dashboard without the camera detector")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    clean_expired_events()
    server = DashboardServer(port=args.port).start()
    print(f"Event review dashboard: {server.url}")
    print("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.close()


if __name__ == "__main__":
    main()
