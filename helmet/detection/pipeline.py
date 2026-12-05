"""Per-source pipeline: track, zoom, confirm and save events for one camera, browser or video."""

from collections import deque
import threading
import time
from pathlib import Path
import cv2
import numpy as np
from helmet.cameras import in_zone
from helmet.events import associate_objects, save_event

from helmet.detection.settings import (
    CONFIRMATION_FRAMES, DETECTION_CONFIDENCE, FACE_EVERY, INFERENCE_SIZE, OBJECT_CONFIDENCE, ZOOM_CONFIDENCE,
)
from helmet.detection.focus import (
    CaptureState, EventConfirmation, adaptive_zoom, belongs_to_focus, draw_detections, face_targets,
    too_close, zoom_region,
)
from helmet.detection.model import detect_faces, read_detections, reset_tracks, run_model


class SourcePipeline:
    """Detection, confirmation and capture state for one input source (browser, video, or a CCTV camera)."""

    def __init__(self, key, model, face_detector, thresholds, zoom_threshold=ZOOM_CONFIDENCE):
        self.key = key
        self.model = model
        self.face_detector = face_detector
        self.thresholds = thresholds
        self.zoom_threshold = zoom_threshold
        self.frames = 0
        self.recent = deque(maxlen=30)
        self.fps = 0.0
        self.events = 0
        self.ptz, self.ptz_config = None, None
        self.ptz_lock = threading.Lock()
        self.reset()

    def configure_ptz(self, config):
        """Follow distant riders with an ONVIF PTZ camera; None turns it off. Rebuilt only when the login changes."""
        if config == self.ptz_config:
            return
        from helmet.ptz import from_config
        self.ptz_config, self.ptz = config, from_config(config)

    def _steer(self, target, width, height):
        """Send a PTZ move in the background: a slow or offline camera must never stall detection."""
        if self.ptz is None or not self.ptz_lock.acquire(blocking=False):
            return
        follower, box, now = self.ptz, list(target["box"]) if target else None, time.monotonic()

        def step():
            try:
                if box is None:
                    follower.idle(now)
                else:
                    follower.update(box, width, height, now)
            finally:
                self.ptz_lock.release()
        threading.Thread(target=step, daemon=True, name=f"ptz-{self.key}").start()

    def reset(self):
        self.captures = CaptureState()
        self.confirmations = EventConfirmation()
        self.last_faces, self.face_misses = [], 0
        self.cached_faces = []
        reset_tracks(self.model)

    def _qualifies(self, detection):
        threshold = self.zoom_threshold if detection.get("zoomed") else \
            self.thresholds.get(detection.get("class_name"), DETECTION_CONFIDENCE)
        return detection["confidence"] >= threshold

    def process(self, frame, source, dashboard, alerts=None, zone=None):
        result = run_model(
            self.model.track,
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.15,
            iou=0.4,
            imgsz=INFERENCE_SIZE,
            classes=[0, 1, 2, 3, 4],
            verbose=False,
        )[0]
        detections = read_detections(result, self.model, locator=True)
        # Faces only steer zoom focus, so refreshing them every FACE_EVERY frames is enough.
        if self.frames % FACE_EVERY == 0:
            self.cached_faces = detect_faces(frame, self.face_detector)
        faces, self.last_faces, self.face_misses = face_targets(
            self.cached_faces, self.last_faces, self.face_misses
        )
        detections.extend(faces)
        target = self.captures.select(detections, self.frames, time.monotonic())
        zoomed, region = zoom_region(frame, detections, target)
        if self.ptz is not None:
            self._steer(target if target and target.get("class_name") != "face" else None,
                        frame.shape[1], frame.shape[0])
        focused_head = any(self._qualifies(item) and belongs_to_focus(
            associate_objects(item, detections), target, item
        ) for item in detections if item["class_name"] in {"helmet", "no-helmet"})
        if target and region and not focused_head:
            left, top, zoom = region
            close_result = run_model(self.model.predict, zoomed, conf=min(self.zoom_threshold, *OBJECT_CONFIDENCE.values()),
                                              imgsz=INFERENCE_SIZE,
                                              classes=[0, 1, 2, 4], verbose=False)[0]
            detections.extend(read_detections(close_result, self.model, min_confidence=self.zoom_threshold,
                                              offset=(left, top), scale=zoom,
                                              track_id_override=target.get("track_id") if target else None))

        eligible = []
        close_heads = 0
        for event_detection in (item for item in detections if item["class_name"] in {"helmet", "no-helmet"}):
            if too_close(event_detection, frame.shape[0]):
                close_heads += 1
                continue
            association = associate_objects(event_detection, detections)
            if self._qualifies(event_detection) and (
                not event_detection.get("zoomed") or belongs_to_focus(association, target, event_detection)
            ) and in_zone(zone, event_detection["box"], frame.shape[1], frame.shape[0]):
                eligible.append((event_detection, association))
        now = time.monotonic()
        saved = []
        for event_detection, association in self.confirmations.update(eligible, now):
            event = save_event(frame, event_detection, detections, association, root=dashboard.storage,
                               confirmation_frames=CONFIRMATION_FRAMES, source=source)
            self.confirmations.saved(event_detection, association, now)
            if self.captures.current and belongs_to_focus(association, target, event_detection):
                self.captures.saved(now)
            self.events += 1
            saved.append(event)
            print(f"Saved {event['category']} {event['id']} from {self.key} — review at {dashboard.url}")
            if alerts is not None:
                folder = Path(dashboard.storage) / event["date"] / event["category"] / event["id"]
                alerts.notify(event, folder / "person.jpg")

        visible = [item for item in detections
                   if item["class_name"] not in {"helmet", "no-helmet"}
                   or (self._qualifies(item) and not too_close(item, frame.shape[0]))]
        # Lightweight result for clients that show their own camera locally (phones): boxes instead of a picture.
        dashboard.update_detections(self.key, {
            "width": int(frame.shape[1]), "height": int(frame.shape[0]),
            "boxes": [{"label": item["class_name"], "box": [int(v) for v in item["box"]],
                       "confidence": None if item.get("confidence") is None else round(float(item["confidence"]), 2)}
                      for item in visible if item["class_name"] != "face"],
            "too_close": bool(close_heads), "zoom": round(float(region[2]), 1) if region else None,
            "saved": len(saved), "at": time.time()})
        annotated = draw_detections(frame.copy(), visible)
        if close_heads:
            cv2.rectangle(annotated, (0, 0), (frame.shape[1], 34), (20, 20, 20), -1)
            cv2.putText(annotated, "Too close to judge - move back (about 1.5-2 m)", (10, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
        if zone:
            outline = np.array([[int(x * frame.shape[1]), int(y * frame.shape[0])] for x, y in zone], dtype=np.int32)
            cv2.polylines(annotated, [outline], True, (0, 220, 255), 2)
        preview = adaptive_zoom(annotated, detections, target)
        if region:  # tell the viewer that the distant rider is being enlarged
            label = f"Auto-zoom {region[2]:.1f}x on distant rider"
            size = max(0.6, preview.shape[1] / 1500)  # readable at 720p and 1080p
            thickness = max(2, round(size * 2))
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)
            pad = int(12 * size)
            cv2.rectangle(preview, (0, 0), (text_w + 2 * pad, text_h + 2 * pad), (20, 20, 20), -1)
            cv2.putText(preview, label, (pad, text_h + pad), cv2.FONT_HERSHEY_SIMPLEX, size, (191, 212, 45), thickness)
        ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            dashboard.update_frame(encoded.tobytes(), source=self.key)
        self.frames += 1
        self.recent.append(time.monotonic())
        if len(self.recent) >= 2 and self.recent[-1] > self.recent[0]:
            self.fps = (len(self.recent) - 1) / (self.recent[-1] - self.recent[0])
        dashboard.update_metrics(self.key, {"fps": round(self.fps, 2), "frames": self.frames, "events": self.events})
        return saved
