"""Pages, static files, health check and sign-in/out routes."""

import time

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from helmet import auth
from helmet.events import (
    record_audit,
)

from helmet.web.security import (
    SESSION_COOKIE, STATIC, STATIC_FILES, _is_loopback,
)


def register(app, owner, ctx):
    current_user, _require, audit, read_json, _filters = (
        ctx.current_user, ctx.require, ctx.audit, ctx.read_json, ctx.filters)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/static/{name}")
    def static(name: str):
        if name not in STATIC_FILES:
            raise HTTPException(404, "Not found")
        return FileResponse(STATIC / name, media_type=STATIC_FILES[name], headers={"Cache-Control": "no-cache"})

    @app.get("/helmet-certificate.crt")
    def certificate():
        """Public TLS certificate, so phones can trust this Mac's dashboard. Never the private key."""
        cert = owner.tls_cert
        if not cert or not cert.is_file():
            raise HTTPException(404, "Not found")
        return FileResponse(cert, media_type="application/x-x509-ca-cert", filename="Helmet-Mac-certificate.crt")

    @app.get("/healthz")
    def health():
        return {"ok": True, "version": owner.version}

    # -------------------------------------------------------------- session

    @app.get("/api/session")
    def session(request: Request):
        user = current_user(request)
        setup = owner.require_auth and auth.user_count(owner.storage) == 0
        return {"auth_enabled": owner.require_auth, "user": user, "setup_required": setup,
                "permissions": sorted(auth.PERMISSIONS.get(user["role"], ())) if user else []}

    def login_response(user, request):
        token = auth.create_session(owner.storage, user["username"])
        response = JSONResponse({"user": user})
        response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="strict", path="/",
                            secure=request.url.scheme == "https", max_age=auth.SESSION_HOURS * 3600)
        return response

    @app.post("/api/setup")
    async def setup(request: Request):
        if not owner.require_auth or auth.user_count(owner.storage):
            raise HTTPException(409, "Setup is already complete")
        if not _is_loopback(request.client.host if request.client else ""):
            raise HTTPException(403, "Create the first admin from the computer running Helmet")
        data = await read_json(request)
        with owner.setup_lock:
            if auth.user_count(owner.storage):
                raise HTTPException(409, "Setup is already complete")
            user = auth.create_user(owner.storage, data.get("username"), data.get("password"), "admin")
        audit(user, "setup_admin", user["username"])
        return login_response(user, request)

    @app.post("/api/login")
    async def login(request: Request):
        data = await read_json(request)
        client = request.client.host if request.client else "?"
        failures, until = owner.login_failures.get(client, (0, 0))
        if until > time.monotonic():
            raise HTTPException(429, "Too many failed sign-ins. Wait a minute and retry.")
        user = auth.authenticate(owner.storage, data.get("username", ""), data.get("password", ""))
        if not user:
            failures += 1
            owner.login_failures[client] = (failures, time.monotonic() + 60 if failures >= 5 else 0)
            record_audit(owner.storage, str(data.get("username", ""))[:64], "login_failed", client)
            raise HTTPException(401, "Wrong username or password")
        owner.login_failures.pop(client, None)
        audit(user, "login", client)
        return login_response(user, request)

    @app.post("/api/logout")
    def logout(request: Request):
        auth.end_session(owner.storage, request.cookies.get(SESSION_COOKIE))
        response = JSONResponse({"ok": True})
        response.delete_cookie(SESSION_COOKIE, path="/")
        return response

    ctx.login_response = login_response
