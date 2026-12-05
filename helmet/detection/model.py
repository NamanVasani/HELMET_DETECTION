"""YOLO model helpers: device choice with CPU fallback, box parsing, face locator, tracker reset."""

import os

from helmet.detection.settings import DETECTION_CONFIDENCE, OBJECT_CONFIDENCE


def pick_device(choice=None):
    """Apple GPU when present (2026-11-22: full pipeline 7.1 vs 6.3 fps at 1080p, 3/3 runs, no hangs).

    HELMET_DEVICE=cpu turns it off; any other value (e.g. cuda:0) is passed to ultralytics as is.
    """
    choice = os.environ.get("HELMET_DEVICE", "auto") if choice is None else choice
    if choice in ("", "cpu"):
        return {}
    if choice == "auto":
        try:
            import torch
            return {"device": "mps"} if torch.backends.mps.is_available() else {}
        except Exception:  # noqa: BLE001 - no torch GPU support means CPU
            return {}
    return {"device": choice}


DEVICE = pick_device()


def run_model(call, *args, **kwargs):
    """Run model.track/predict on DEVICE; if the GPU errors, switch to the CPU for good instead of stopping."""
    global DEVICE
    try:
        return call(*args, **kwargs, **DEVICE)
    except RuntimeError as error:
        if not DEVICE:
            raise
        print(f"GPU inference failed ({error}); continuing on the CPU.")
        DEVICE = {}
        return call(*args, **kwargs)


def read_detections(result, model, min_confidence=DETECTION_CONFIDENCE, offset=(0, 0), scale=1.0,
                    track_id_override=None, locator=False):
    detections = []
    if result.boxes is None:
        return detections
    for box in result.boxes:
        confidence = float(box.conf[0].item())
        class_id = int(box.cls[0].item())
        class_name = model.names[class_id]
        if confidence < min(min_confidence, OBJECT_CONFIDENCE.get(class_name, 1.0)) and class_name != "rider" and not (
            locator and class_name in {"helmet", "no-helmet"}
        ):
            continue
        coords = [int(value) for value in box.xyxy[0].cpu().tolist()]
        x_offset, y_offset = offset
        coords = [int(coords[0] / scale + x_offset), int(coords[1] / scale + y_offset),
                  int(coords[2] / scale + x_offset), int(coords[3] / scale + y_offset)]
        track_id = (track_id_override if track_id_override is not None else
                    int(box.id[0].item()) if box.id is not None and scale == 1.0 else None)
        detections.append({"class_name": class_name, "confidence": confidence,
                           "track_id": track_id, "box": coords, "zoomed": scale != 1.0})
    return detections


def detect_faces(frame, detector):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None:
        return []
    return [{"class_name": "face", "confidence": float(rest[-1]) if rest else None, "track_id": None,
             "box": [int(x), int(y), int(x + w), int(y + h)], "zoomed": False}
            for x, y, w, h, *rest in faces]


def reset_tracks(model):
    for tracker in getattr(model.predictor, "trackers", None) or []:
        tracker.reset()
