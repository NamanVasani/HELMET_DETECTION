"""HTTP hardening for the dashboard: allowed hosts, security headers and the code version hash."""

import hashlib
import ipaddress
from pathlib import Path

from fastapi.responses import JSONResponse


from helmet.paths import ROOT as PROJECT

STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_PORT = 8003
SESSION_COOKIE = "helmet_session"
MAX_VIDEO_BYTES = 250 * 1024 * 1024
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
RUNTIME_GLOBS = ("app.py", "dashboard.py", "helmet/**/*.py", "helmet/web/static/*")
CSP = ("default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self'; "
       "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
STATIC_FILES = {"app.js": "text/javascript; charset=utf-8", "app.css": "text/css; charset=utf-8",
                "icon.svg": "image/svg+xml"}


def code_version(project=PROJECT):
    """Short hash of the runtime source files, used to detect a stale installed service."""
    digest = hashlib.sha256()
    project = Path(project)
    files = sorted({path for pattern in RUNTIME_GLOBS for path in project.glob(pattern)
                    if path.is_file() and "__pycache__" not in path.parts})
    for path in files:
        digest.update(path.relative_to(project).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _is_loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


class HostOriginMiddleware:
    """Reject foreign Host headers (DNS rebinding) and cross-site Origins; add security headers."""

    def __init__(self, app, owner):
        self.app = app
        self.owner = owner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope["headers"]}
        host = headers.get("host", "").lower()
        origin = headers.get("origin")
        if not self.owner.host_allowed(host) or (
                origin is not None and origin not in {f"http://{host}", f"https://{host}"}):
            response = JSONResponse({"error": "Use this dashboard from its configured address"}, status_code=403)
            return await response(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                extra = [(b"x-content-type-options", b"nosniff"), (b"x-frame-options", b"DENY"),
                         (b"referrer-policy", b"no-referrer"), (b"content-security-policy", CSP.encode()),
                         (b"permissions-policy", b"camera=(self), microphone=(), geolocation=()")]
                message["headers"] = list(message.get("headers", [])) + extra
            await send(message)

        await self.app(scope, receive, send_with_headers)
