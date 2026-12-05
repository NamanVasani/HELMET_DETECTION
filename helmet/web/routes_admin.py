"""Admin routes: cameras, alert settings, users, password and audit log."""

from datetime import date
import re

from fastapi import HTTPException, Request
from fastapi.responses import Response

from helmet import auth
from helmet.events import (
    list_audit,
)



def register(app, owner, ctx):
    _current_user, require, audit, read_json, _filters = (
        ctx.current_user, ctx.require, ctx.audit, ctx.read_json, ctx.filters)
    login_response = ctx.login_response

    @app.get("/api/cameras")
    def cameras_list(request: Request):
        require(request, "view")
        from helmet.cameras import load_cameras, public_camera
        with owner.frame_lock:
            statuses = dict(owner.camera_status)
            metrics = dict(owner.metrics)
        return {"cameras": [public_camera(camera, {**statuses.get(camera["id"], {}),
                                                   **metrics.get(f"camera:{camera['id']}", {})})
                            for camera in load_cameras(owner.storage)]}

    @app.get("/api/cameras/{camera_id}/snapshot")
    def camera_snapshot(request: Request, camera_id: str):
        """Latest processed picture from a CCTV camera, used to draw its watch zone."""
        require(request, "admin")
        if not re.fullmatch(r"[0-9a-f]{1,32}", camera_id):
            raise HTTPException(404, "Not found")
        with owner.frame_lock:
            frame = owner.frames.get(f"camera:{camera_id}")
        if frame is None:
            raise HTTPException(404, "No picture from this camera yet. Check that it is connected.")
        return Response(frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.put("/api/cameras")
    async def cameras_save(request: Request):
        user = require(request, "admin")
        from helmet.cameras import load_cameras, public_camera, save_cameras
        data = await read_json(request, limit=20_000)
        existing = {camera["id"]: camera for camera in load_cameras(owner.storage)}
        incoming = []
        for camera in data.get("cameras", []):
            if not isinstance(camera, dict):
                raise HTTPException(400, "Invalid camera")
            previous = existing.get(camera.get("id"))
            # The browser only sees redacted URLs; keep the stored URL when it was not edited.
            if previous and (not camera.get("url") or camera.get("url") == public_camera(previous)["url"]):
                camera = {**camera, "url": previous["url"]}
            # The browser never sees the PTZ password: keep the stored login unless a new one was sent.
            if previous and previous.get("ptz") and not isinstance(camera.get("ptz"), dict):
                camera = {**camera, "ptz": previous["ptz"]}
            elif previous and previous.get("ptz") and isinstance(camera.get("ptz"), dict) \
                    and not camera["ptz"].get("password") and camera["ptz"].get("host") == previous["ptz"]["host"]:
                camera = {**camera, "ptz": {**previous["ptz"], **{k: v for k, v in camera["ptz"].items() if v}}}
            incoming.append(camera)
        saved = save_cameras(owner.storage, incoming)
        audit(user, "cameras_saved", f"{len(saved)} cameras", {"names": [camera["name"] for camera in saved]})
        return {"cameras": [public_camera(camera) for camera in saved]}

    @app.get("/api/settings/alerts")
    def alerts_get(request: Request):
        require(request, "admin")
        from helmet.alerts import load_settings, public_settings
        return public_settings(load_settings(owner.storage))

    @app.put("/api/settings/alerts")
    async def alerts_put(request: Request):
        user = require(request, "admin")
        from helmet.alerts import public_settings, save_settings
        data = await read_json(request, limit=20_000)
        saved = save_settings(owner.storage, data)
        audit(user, "alerts_saved", "", {"enabled": saved["enabled"], "webhook": bool(saved["webhook_url"]),
                                         "email": saved["email_enabled"]})
        return public_settings(saved)

    @app.post("/api/alerts/test")
    def alerts_test(request: Request):
        user = require(request, "admin")
        from helmet.alerts import AlertDispatcher
        dispatcher = owner.alerts or AlertDispatcher(owner.storage)
        now = date.today().isoformat()
        sample = {"id": "event_test", "date": now, "timestamp": now + "T00:00:00", "category": "no_helmet",
                  "plate_text": "TEST", "event_detection": {"confidence": 0.99},
                  "source": {"type": "test", "camera": "Test alert"}}
        try:
            result = dispatcher.deliver(sample, force=True)
        except Exception as exc:
            audit(user, "alert_test_failed", "", {"error": str(exc)[:300]})
            raise HTTPException(502, f"Alert failed: {exc}") from exc
        audit(user, "alert_test", "", {"result": result})
        return {"result": result}

    @app.get("/api/users")
    def users_list(request: Request):
        require(request, "admin")
        return {"users": auth.list_users(owner.storage), "roles": list(auth.ROLES)}

    @app.post("/api/users")
    async def users_create(request: Request):
        user = require(request, "admin")
        data = await read_json(request)
        created = auth.create_user(owner.storage, data.get("username"), data.get("password"),
                                   data.get("role", "reviewer"))
        audit(user, "user_created", created["username"], {"role": created["role"]})
        return created

    @app.patch("/api/users/{username}")
    async def users_update(request: Request, username: str):
        user = require(request, "admin")
        data = await read_json(request)
        updated = auth.update_user(owner.storage, username, data.get("role") or None, data.get("password") or None)
        audit(user, "user_updated", username, {"role": data.get("role"), "password_changed": bool(data.get("password"))})
        return updated

    @app.delete("/api/users/{username}")
    def users_delete(request: Request, username: str):
        user = require(request, "admin")
        if username == user["username"]:
            raise HTTPException(400, "You cannot delete your own account")
        auth.delete_user(owner.storage, username)
        audit(user, "user_deleted", username)
        return {"removed": True}

    @app.post("/api/account/password")
    async def change_password(request: Request):
        user = require(request, "view")
        data = await read_json(request)
        if not auth.authenticate(owner.storage, user["username"], data.get("current", "")):
            raise HTTPException(403, "Current password is wrong")
        auth.update_user(owner.storage, user["username"], password=data.get("password"))
        audit(user, "password_changed", user["username"])
        return login_response(user, request)

    @app.get("/api/audit")
    def audit_list(request: Request):
        require(request, "admin")
        return {"entries": list_audit(owner.storage, int(request.query_params.get("limit", 200)))}
