"""Event review routes: status, list, stats, review, delete, bulk, export, report, media."""

import asyncio
from datetime import date, timedelta
import re
import tempfile
import time

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse

from helmet.events import (
    RETENTION_DAYS, KEEP_CONFIRMED, PRIVACY_MODE, bulk_apply, delete_event, event_folder, event_stats,
    repeat_offenders, export_csv, export_zip, get_setting, query_events, update_review,
)



def register(app, owner, ctx):
    _current_user, require, audit, read_json, filters = (
        ctx.current_user, ctx.require, ctx.audit, ctx.read_json, ctx.filters)

    @app.get("/api/status")
    def status(request: Request):
        if owner.require_auth:
            require(request, "view")
        with owner.frame_lock:
            data = {"status": owner.status, "video": dict(owner.video), "metrics": dict(owner.metrics),
                    "cameras": dict(owner.camera_status), "sources": sorted(owner.frames)}
        alerts = owner.alerts
        data.update({"camera_enabled": owner.accept_frames, "video_enabled": owner.accept_video,
                     "detector_managed": owner.detector_managed, "version": owner.version,
                     "retention_days": RETENTION_DAYS, "keep_confirmed": KEEP_CONFIRMED,
                     "privacy_mode": PRIVACY_MODE,
                     "backup": get_setting(owner.storage, "backup_last"),
                     "alerts": {"sent": alerts.sent, "last_error": alerts.last_error} if alerts else None})
        return data

    @app.get("/api/events")
    def events(request: Request):
        require(request, "view")
        values = filters(request)
        try:
            limit = int(request.query_params.get("limit", 200))
            offset = int(request.query_params.get("offset", 0))
        except ValueError as exc:
            raise HTTPException(400, "invalid paging") from exc
        if not any(values.values()):
            values["start"] = values["end"] = date.today().isoformat()
        try:
            found, total = query_events(owner.storage, limit=limit, offset=offset, **values)
        except ValueError as exc:
            raise HTTPException(400, "invalid date" if "date" in str(exc).lower() else str(exc)) from exc
        return {"events": found, "total": total, "limit": limit, "offset": offset}

    @app.get("/api/stats")
    def stats(request: Request):
        require(request, "view")
        params = request.query_params
        end = params.get("end") or date.today().isoformat()
        start = params.get("start") or (date.fromisoformat(end) - timedelta(days=29)).isoformat()
        return event_stats(owner.storage, start, end, params.get("camera") or None)

    @app.get("/api/offenders")
    def offenders(request: Request):
        require(request, "view")
        params = request.query_params
        end = params.get("end") or date.today().isoformat()
        start = params.get("start") or (date.fromisoformat(end) - timedelta(days=29)).isoformat()
        return {"offenders": repeat_offenders(owner.storage, start, end, params.get("camera") or None,
                                              min_count=int(params.get("min", 2)))}

    @app.post("/api/review")
    async def review(request: Request):
        user = require(request, "review")
        data = await read_json(request)
        try:
            result = update_review(data["date"], data["id"], data["status"], data.get("plate_text", ""),
                                   owner.storage)
        except (KeyError, TypeError) as exc:
            raise HTTPException(400, f"Missing or invalid field: {exc}") from exc
        audit(user, "review", f"{data['date']}/{data['id']}",
              {"status": data["status"], "plate_text": result["plate_text"]})
        return result

    @app.post("/api/delete")
    async def delete(request: Request):
        user = require(request, "delete")
        data = await read_json(request)
        try:
            removed = delete_event(data["date"], data["id"], owner.storage)
        except (KeyError, TypeError) as exc:
            raise HTTPException(400, f"Missing or invalid field: {exc}") from exc
        audit(user, "delete", f"{data['date']}/{data['id']}")
        return {"removed": removed}

    @app.post("/api/bulk")
    async def bulk(request: Request):
        data = await read_json(request, limit=200_000)
        action = data.get("action")
        user = require(request, "delete" if action == "delete" else "review")
        status_value = data.get("status")
        if action == "review" and status_value not in ("needs_review", "confirmed", "false_positive"):
            raise HTTPException(400, "Invalid review status")
        results = bulk_apply(data.get("items"), action, owner.storage, status=status_value)
        audit(user, f"bulk_{action}", f"{sum(item['ok'] for item in results)} events",
              {"status": status_value, "failed": sum(not item["ok"] for item in results)})
        return {"results": results}

    def export_events(request):
        values = filters(request)
        if not any(values.values()):
            values["start"] = values["end"] = date.today().isoformat()
        found, _total = query_events(owner.storage, limit=5000, **values)
        return found, values

    def export_name(values, suffix):
        label = "-".join(str(values[key]) for key in ("start", "end") if values.get(key)) or "all"
        return re.sub(r"[^A-Za-z0-9_.-]", "_", f"helmet-events-{label}.{suffix}")

    @app.get("/api/export.csv")
    def export_csv_route(request: Request):
        user = require(request, "export")
        found, values = export_events(request)
        audit(user, "export_csv", f"{len(found)} events", values)
        return Response(export_csv(found), media_type="text/csv; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="{export_name(values, "csv")}"'})

    @app.get("/api/export.zip")
    def export_zip_route(request: Request):
        user = require(request, "export")
        found, values = export_events(request)
        audit(user, "export_zip", f"{len(found)} events", values)
        spooled = tempfile.SpooledTemporaryFile(max_size=32 * 1024 * 1024)
        export_zip(found, owner.storage, spooled)
        spooled.seek(0)

        def chunks():
            try:
                while chunk := spooled.read(1024 * 1024):
                    yield chunk
            finally:
                spooled.close()

        return StreamingResponse(chunks(), media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{export_name(values, "zip")}"'})

    @app.get("/api/report.pdf")
    def report(request: Request):
        user = require(request, "export")
        from helmet.reports_pdf import build_report
        params = request.query_params
        end = params.get("end") or date.today().isoformat()
        start = params.get("start") or end
        camera = params.get("camera") or None
        pdf = build_report(owner.storage, start, end, camera)
        audit(user, "report_pdf", f"{start}..{end}", {"camera": camera})
        return Response(pdf, media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="helmet-report-{start}-{end}.pdf"'})

    @app.get("/media/{day}/{category}/{event_id}/{name}")
    def media(request: Request, day: str, category: str, event_id: str, name: str):
        require(request, "view")
        if not (re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) and category in {"helmet", "no_helmet"}
                and re.fullmatch(r"event_[\w-]{1,80}", event_id) and name in {"person.jpg", "plate.jpg", "event.jpg"}):
            raise HTTPException(404, "Not found")
        try:
            folder = event_folder(owner.storage, day, event_id, category)
        except ValueError as exc:
            raise HTTPException(404, "Not found") from exc
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise HTTPException(404, "Not found")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/stream")
    async def stream(request: Request):
        require(request, "view")
        source = request.query_params.get("source", "live")
        with owner.frame_lock:
            available = source in owner.frames
        if not available and not owner.accept_frames:
            raise HTTPException(503, "No live detector is running")

        async def frames():
            last, sent_at = None, 0.0
            while not owner.stopping.is_set():
                with owner.frame_lock:
                    frame = owner.frames.get(source)
                # Send new frames immediately and repeat the latest one twice a second as a keep-alive.
                if frame is not None and (frame is not last or time.monotonic() - sent_at >= 0.5):
                    last, sent_at = frame, time.monotonic()
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(frame)).encode()
                           + b"\r\n\r\n" + frame + b"\r\n")
                await asyncio.sleep(0.08)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})
