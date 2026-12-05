"""Live input routes: MJPEG stream, detector restart, browser frames and video upload."""

from pathlib import Path
import queue
import tempfile
from urllib.parse import unquote

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse


from helmet.web.security import (
    MAX_VIDEO_BYTES, VIDEO_SUFFIXES,
)


def register(app, owner, ctx):
    _current_user, require, audit, _read_json, _filters = (
        ctx.current_user, ctx.require, ctx.audit, ctx.read_json, ctx.filters)

    @app.post("/api/detector/restart")
    def restart(request: Request):
        user = require(request, "camera")
        if not owner.detector_managed:
            raise HTTPException(503, "Run app.py to manage the detector")
        owner.restart_detector.set()
        audit(user, "detector_restart")
        return JSONResponse({"restarting": True}, status_code=202)

    @app.post("/api/frame")
    async def frame(request: Request):
        require(request, "camera")
        if not owner.accept_frames:
            raise HTTPException(503, "Camera detector is not running")
        length = int(request.headers.get("content-length") or 0)
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type != "image/jpeg" or not 0 < length <= 5 * 1024 * 1024:
            return JSONResponse({"error": "Invalid camera frame"}, status_code=400)
        body = await request.body()
        if len(body) != length or not body.startswith(b"\xff\xd8"):
            return JSONResponse({"error": "Invalid JPEG frame"}, status_code=400)
        owner.update_input_frame(body)
        with owner.frame_lock:
            latest = owner.detections.get("browser")
        # Return the latest result so the phone can draw boxes over its own live camera (no picture round trip).
        return JSONResponse({"accepted": True, "detections": latest}, status_code=202)

    @app.post("/api/video")
    async def video(request: Request):
        user = require(request, "video")
        if not owner.accept_video:
            raise HTTPException(503, "Video analysis needs the detector (run app.py)")
        with owner.frame_lock:
            busy = owner.video["state"] in {"uploading", "queued", "processing"}
            if not busy:
                owner.video = {"state": "uploading", "frames": 0, "total": 0, "error": ""}
        if busy:
            return JSONResponse({"error": "Wait for the current video to finish"}, status_code=409)
        temporary = None
        try:
            length = int(request.headers.get("content-length") or 0)
            filename = unquote(request.headers.get("x-file-name", ""))
            suffix = Path(filename).suffix.lower()
            if not 0 < length <= MAX_VIDEO_BYTES:
                raise ValueError("Video must be no larger than 250 MB")
            if suffix not in VIDEO_SUFFIXES:
                raise ValueError("Unsupported video format")
            temporary = tempfile.NamedTemporaryFile(prefix="helmet_video_", suffix=suffix, delete=False)
            received = 0
            try:
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > length:
                        raise ValueError("Upload is larger than declared")
                    temporary.write(chunk)
            finally:
                temporary.close()
            if received != length:
                raise ValueError("Incomplete video upload")
            with owner.frame_lock:
                owner.video_queue.put_nowait({"path": temporary.name,
                                              "filename": Path(filename.replace("\\", "/")).name[:255],
                                              "id": Path(temporary.name).stem})
                owner.video = {"state": "queued", "frames": 0, "total": 0, "error": ""}
        except queue.Full:
            Path(temporary.name).unlink(missing_ok=True)
            owner.update_video("failed", error="A video is already queued")
            return JSONResponse({"error": "A video is already queued"}, status_code=409)
        except (ValueError, OSError) as exc:
            if temporary is not None:
                Path(temporary.name).unlink(missing_ok=True)
            owner.update_video("failed", error=str(exc))
            return JSONResponse({"error": str(exc)}, status_code=400)
        audit(user, "video_upload", Path(filename.replace("\\", "/")).name[:255], {"bytes": length})
        return JSONResponse({"queued": True}, status_code=202)

    @app.post("/api/video/cancel")
    def video_cancel(request: Request):
        user = require(request, "video")
        with owner.frame_lock:
            state = owner.video["state"]
        if state not in {"queued", "processing"}:
            raise HTTPException(409, "No video analysis is running")
        if state == "queued":
            job = owner.next_video()
            if job:
                Path(job["path"]).unlink(missing_ok=True)
            owner.update_video("failed", error="Video analysis canceled.")
        else:
            owner.cancel_video.set()
        audit(user, "video_cancel")
        return JSONResponse({"canceling": True}, status_code=202)
