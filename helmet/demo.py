"""Stateless demo inference for the Hugging Face Space: image or short video in, boxes out.

Uses the same model, calibrated thresholds (thresholds.json), box parsing and colours as the live app, but none of
the dashboard, storage or camera code. Nothing is saved.
"""
from collections import Counter
from pathlib import Path

import cv2

from helmet.detection.focus import draw_detections, visible_detections
from helmet.detection.model import read_detections, run_model
from helmet.detection.settings import INFERENCE_SIZE
from helmet.model_files import ensure_model

MAX_VIDEO_SECONDS = 20
MAX_VIDEO_SIDE = 960
CLASSES = [0, 1, 2, 3, 4]


def load_model(path=None):
    from ultralytics import YOLO
    return YOLO(ensure_model(path))


def _detect(model, frame_bgr, track):
    call = model.track if track else model.predict
    extra = {"persist": True, "tracker": "bytetrack.yaml"} if track else {}
    result = run_model(call, frame_bgr, conf=0.15, iou=0.4, imgsz=INFERENCE_SIZE, classes=CLASSES, verbose=False,
                       **extra)[0]
    # locator=True keeps low-confidence heads so visible_detections can apply the calibrated per-class thresholds.
    return visible_detections(read_detections(result, model, locator=True))


def summarize(detections):
    counts = Counter(item["class_name"] for item in detections)
    return {name: counts.get(name, 0) for name in ("helmet", "no-helmet", "rider", "bike", "number-plate")}


def annotate_image(model, image_rgb):
    """RGB array in, (annotated RGB array, class counts, detections) out."""
    frame = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    detections = _detect(model, frame, track=False)
    annotated = draw_detections(frame.copy(), detections)
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), summarize(detections), detections


def annotate_video(model, source, output, max_seconds=MAX_VIDEO_SECONDS):
    """Track riders through the first max_seconds of a video; write an annotated mp4. Returns (path, summary)."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("This video could not be decoded")
    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    fps = fps if 1 <= fps <= 120 else 25.0
    writer, frames, tracks = None, 0, {}
    for tracker in getattr(model.predictor, "trackers", None) or []:
        tracker.reset()
    try:
        while frames < int(fps * max_seconds):
            ok, frame = capture.read()
            if not ok:
                break
            scale = MAX_VIDEO_SIDE / max(frame.shape[:2])
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (frame.shape[1], frame.shape[0]))
            detections = _detect(model, frame, track=True)
            for item in detections:
                if item["class_name"] in {"helmet", "no-helmet"} and item.get("track_id") is not None:
                    tracks[item["track_id"]] = item["class_name"]
            writer.write(draw_detections(frame, detections))
            frames += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not frames:
        raise ValueError("The video contains no decodable frames")
    people = Counter(tracks.values())
    return Path(output), {"frames": frames, "seconds": round(frames / fps, 1),
                          "tracked_heads": {"helmet": people.get("helmet", 0), "no-helmet": people.get("no-helmet", 0)}}
