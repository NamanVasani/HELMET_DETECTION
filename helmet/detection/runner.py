"""Detector main loop: loads the model, serves the dashboard and feeds every input source."""

import time
import traceback
import os
import math
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from helmet.web.server import DashboardServer
from helmet.events import TESSERACT, clean_expired_events

from helmet.model_files import ensure_model
from helmet.paths import THRESHOLDS_FILE
from helmet.detection.settings import (
    CAMERA_HEIGHT, CAMERA_WIDTH, EXPECTED_CLASSES, FACE_MODEL_PATH, FULL_FRAME_THRESHOLDS, MODEL_PATH,
    ZOOM_CONFIDENCE,
)
from helmet.detection.pipeline import SourcePipeline
from helmet.detection.thresholds import load_thresholds, load_zoom_threshold


def run_detector(dashboard, cameras=None, alerts=None):
    cv2.setNumThreads(min(2, os.cpu_count() or 1))
    clean_expired_events(dashboard.storage)
    print(f"Events save locally under: {dashboard.storage}")
    dashboard.update_status("Loading helmet detector.")
    video_cap = None
    video_path = None
    video_source = None
    if not TESSERACT:
        print("OCR is not active; install Tesseract OCR to read plate text.")

    try:
        print("Loading helmet detector; open the website to grant camera access.")
        if "HELMET_MODEL" not in os.environ:
            ensure_model(MODEL_PATH)  # first run: download and verify the weights named in model-manifest.json
        model = YOLO(MODEL_PATH)
        names = [model.names[index] for index in range(len(model.names))]
        if names != EXPECTED_CLASSES:
            raise ValueError(f"Helmet model classes must be {EXPECTED_CLASSES}; got {names}")
        thresholds = {**FULL_FRAME_THRESHOLDS, **load_thresholds(MODEL_PATH, THRESHOLDS_FILE)}
        try:
            zoom_threshold = load_zoom_threshold(MODEL_PATH, THRESHOLDS_FILE)
        except (OSError, ValueError):
            zoom_threshold = ZOOM_CONFIDENCE
        pipelines = {}

        def pipeline(key):
            if key not in pipelines:
                face_detector = cv2.FaceDetectorYN.create(
                    str(FACE_MODEL_PATH), "", (CAMERA_WIDTH, CAMERA_HEIGHT), 0.6, 0.3, 5000,
                )
                # Each source needs its own tracker state, so later sources get their own model instance.
                pipelines[key] = SourcePipeline(key, model if not pipelines else YOLO(MODEL_PATH), face_detector,
                                                thresholds, zoom_threshold)
            return pipelines[key]

        pipeline("browser")
        dashboard.accept_frames = True
        dashboard.accept_video = True
        dashboard.update_status("Detector ready. Waiting for browser camera permission.")
        print("Detector ready. Allow camera access in the website to start live detection.")
        next_sync = 0
        from helmet.cameras import CameraHealthMonitor
        health = CameraHealthMonitor()
        while not dashboard.restart_detector.is_set():
            if cameras is not None and time.monotonic() >= next_sync:
                cameras.sync()
                statuses = cameras.statuses()
                dashboard.update_cameras(statuses)
                if alerts is not None and isinstance(statuses, dict):
                    for key, text in health.update(statuses, cameras.names(), time.monotonic()):
                        print(text)
                        alerts.notify_health(key, text)
                next_sync = time.monotonic() + 2
            if video_path is None:
                requested_video = dashboard.next_video()
                if requested_video:
                    dashboard.cancel_video.clear()
                    video_cap = cv2.VideoCapture(requested_video["path"])
                    if video_cap.isOpened():
                        dashboard.update_status("Analyzing uploaded video; live camera is paused.")
                        video_path = requested_video["path"]
                        video_source = {key: requested_video[key] for key in ("filename", "id")}
                        pipeline("video").reset()
                        dashboard.update_video("processing", frames=0, total=int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                        print("Analyzing uploaded video...")
                    else:
                        video_cap.release()
                        video_cap = None
                        Path(requested_video["path"]).unlink(missing_ok=True)
                        dashboard.update_video("failed", error="The uploaded video could not be decoded.")
                        print("Could not open uploaded video.")

            if video_path:
                canceled = dashboard.cancel_video.is_set()
                ret, frame = (False, None) if canceled else video_cap.read()
                if not ret:
                    completed_frames = int(video_cap.get(cv2.CAP_PROP_POS_FRAMES))
                    video_cap.release()
                    video_cap = None
                    Path(video_path).unlink(missing_ok=True)
                    video_path = None
                    video_source = None
                    pipeline("video").reset()
                    if canceled:
                        dashboard.cancel_video.clear()
                        dashboard.update_video("failed", error="Video analysis canceled. Events saved so far remain.")
                    else:
                        dashboard.update_video("complete" if completed_frames else "failed",
                                               error="" if completed_frames else "The video contains no decodable frames.")
                    dashboard.update_status("Video analysis complete. Waiting for browser camera frames.")
                    print("Video analysis complete. Live browser camera resumed.")
                    continue
                frame_index = max(0, int(video_cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
                position = video_cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(position) or position < 0 or (position == 0 and frame_index > 0):
                    fps = video_cap.get(cv2.CAP_PROP_FPS)
                    position = frame_index / fps if math.isfinite(fps) and fps > 0 else None
                source = dict(video_source, type="video", frame=frame_index,
                              position_seconds=round(position, 3) if position is not None else None)
                pipeline("video").process(frame, source, dashboard, alerts)
                dashboard.update_video("processing", frames=int(video_cap.get(cv2.CAP_PROP_POS_FRAMES)))
                continue

            worked = False
            for key, reader in list(cameras.readers.items()) if cameras is not None else []:
                camera_frame = reader.latest()
                if camera_frame is None:
                    continue
                worked = True
                source = {"type": "rtsp", "camera": reader.camera["name"], "camera_id": key,
                          "site": reader.camera.get("site", "")}
                camera_pipeline = pipeline(f"camera:{key}")
                camera_pipeline.configure_ptz(reader.camera.get("ptz"))
                camera_pipeline.process(camera_frame, source, dashboard, alerts, zone=reader.camera.get("zone"))
            frame_data = dashboard.next_frame(timeout=0 if worked else 0.05 if cameras and cameras.readers else 1)
            if frame_data is None:
                continue
            frame = cv2.imdecode(np.frombuffer(frame_data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            dashboard.update_status("Live browser camera and helmet detection are running.")
            pipeline("browser").process(frame, {"type": "camera", "camera": "browser"}, dashboard, alerts)

    finally:
        if video_path:
            dashboard.update_video("failed", error="Analysis was interrupted; saved events remain available.")
        if video_cap is not None:
            video_cap.release()
        if video_path:
            Path(video_path).unlink(missing_ok=True)
        while True:
            queued_video = dashboard.next_video()
            if not queued_video:
                break
            Path(queued_video["path"]).unlink(missing_ok=True)
            dashboard.update_video("failed", error="Queued video canceled during detector restart. Upload it again.")


def main():
    from helmet.alerts import AlertDispatcher, DailyReporter
    from helmet.cameras import CameraManager

    dashboard = DashboardServer().start()
    dashboard.detector_managed = True
    alerts = AlertDispatcher(dashboard.storage)
    DailyReporter(dashboard.storage).start()
    from helmet import backup
    if backup.BACKUP_ENABLED:
        # Back up the storage this server actually uses, into a folder beside it (never a global default).
        destination = Path(os.environ.get("HELMET_BACKUP_DIR") or Path(dashboard.storage).resolve().parent / "backups")
        backup.BackupScheduler(dashboard.storage, destination).start()
    cameras = CameraManager(dashboard.storage)
    dashboard.alerts = alerts
    print(f"Dashboard: {dashboard.url}")
    try:
        while True:
            dashboard.restart_detector.clear()
            dashboard.accept_frames = False
            dashboard.accept_video = False
            try:
                run_detector(dashboard, cameras, alerts)
            except Exception as exc:
                dashboard.accept_frames = False
                dashboard.accept_video = False
                dashboard.update_status(f"Camera detector stopped: {exc}. Retrying in 5 seconds; "
                                        "saved-event review remains available.")
                traceback.print_exc()
                alerts.notify_health("detector", f"Detector stopped: {exc}. It restarts automatically in 5 seconds.")
                dashboard.restart_detector.wait(5)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        cameras.stop_all()
        dashboard.close()
