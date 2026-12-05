"""Calibrated helmet / no-helmet thresholds, read from thresholds.json (the single source of truth)."""

import hashlib
import json
import math
from pathlib import Path

from helmet.detection.settings import DETECTION_CONFIDENCE, ZOOM_CONFIDENCE


def model_digest(model_path):
    """SHA-256 of a checkpoint file, or of every file inside an exported model directory."""
    model_path = Path(model_path)
    digest = hashlib.sha256()
    if model_path.is_dir():
        for path in sorted(item for item in model_path.rglob("*") if item.is_file()):
            digest.update(path.relative_to(model_path).as_posix().encode())
            digest.update(path.read_bytes())
    else:
        digest.update(model_path.read_bytes())
    return digest.hexdigest()


def load_thresholds(model_path, path):
    if not path.is_file():
        return {"helmet": DETECTION_CONFIDENCE, "no-helmet": DETECTION_CONFIDENCE}
    calibration = json.loads(path.read_text())
    if calibration["model_sha256"] != model_digest(model_path):
        raise ValueError("Threshold calibration does not match this model; rerun scripts/evaluate_model.py")
    thresholds = calibration["full_frame"]
    if set(thresholds) != {"helmet", "no-helmet"} or any(
        type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1
        for value in thresholds.values()
    ):
        raise ValueError("Invalid calibrated thresholds")
    return thresholds


def load_zoom_threshold(model_path, path):
    """Calibrated enlarged-crop threshold bound to the same checkpoint, else the 0.50 default."""
    if not path.is_file():
        return ZOOM_CONFIDENCE
    calibration = json.loads(path.read_text())
    value = calibration.get("zoom_crop", ZOOM_CONFIDENCE)
    if calibration.get("model_sha256") != model_digest(model_path) or type(value) not in (int, float) \
            or not math.isfinite(value) or not 0 < value < 1:
        return ZOOM_CONFIDENCE
    return float(value)
