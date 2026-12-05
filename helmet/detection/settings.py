"""Detector tuning constants: camera size, zoom fractions, confirmation frames, object thresholds."""

import json
import os
from pathlib import Path

from helmet.paths import ROOT as PROJECT, THRESHOLDS_FILE

MODEL_PATH = Path(os.environ.get("HELMET_MODEL", next(
    (path for path in (PROJECT / "best.pt", PROJECT / "runs/detect/helmet_v3/weights/best.pt") if path.is_file()),
    PROJECT / "best.pt",
)))
FACE_MODEL_PATH = PROJECT / "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
MAX_DISPLAY_ZOOM = 4.0
# Share of the frame height a zoom target fills. Calibrated 2026-11-19 (reports/zoom-calibration-2026-11-19.json):
# heads at 65% were far larger than anything in training (0.30 correct); 20% gives 0.82, riders do best at 45%.
HEAD_ZOOM_FRACTION = 0.20
RIDER_ZOOM_FRACTION = 0.45
MAX_FOCUS_TARGETS = 3
FACE_MISS_GRACE = 4
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
INFERENCE_SIZE = 800
# Fallback only. The real helmet / no-helmet thresholds live in thresholds.json (written by scripts/evaluate_model.py
# from validation data and bound to the model's SHA-256). 0.80 is used only when that file is missing.
DETECTION_CONFIDENCE = 0.80
ZOOM_CONFIDENCE = 0.50
CONFIRMATION_FRAMES = 3
FOCUS_FRAME_LIMIT = 8
CAPTURE_COOLDOWN = 30
# Run the face locator on every Nth processed frame (1 = every frame).
FACE_EVERY = max(1, int(os.environ.get("HELMET_FACE_EVERY", "2")))
# Heads taller than this share of the frame are too close to judge: the model was trained on riders at road
# distance and mistakes close-up hair for a helmet. 0 disables the guard.
MAX_HEAD_FRACTION = float(os.environ.get("HELMET_MAX_HEAD_FRACTION", "0.45"))


EXPECTED_CLASSES = ["helmet", "no-helmet", "number-plate", "rider", "bike"]


def calibrated_full_frame(path=THRESHOLDS_FILE):
    """Helmet / no-helmet thresholds from thresholds.json; the 0.80 fallback only if the file is absent or broken."""
    try:
        values = json.loads(Path(path).read_text())["full_frame"]
        return {name: float(values[name]) for name in ("helmet", "no-helmet")}
    except (OSError, KeyError, TypeError, ValueError):
        return {"helmet": DETECTION_CONFIDENCE, "no-helmet": DETECTION_CONFIDENCE}


FULL_FRAME_THRESHOLDS = calibrated_full_frame()
# Plates and bikes are context, not violations, so they use a lower bar. Measured 2026-11-22 on the 462 test
# images: at 0.80 no long one-line plate was found (0/33); at 0.35 23/33 long and 67/96 square plates, 80% precise.
OBJECT_CONFIDENCE = {"number-plate": float(os.environ.get("HELMET_PLATE_CONFIDENCE", "0.35")), "bike": 0.35}
