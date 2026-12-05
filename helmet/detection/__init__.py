"""Detection pipeline: YOLOv8 + ByteTrack, adaptive zoom, confirmation and capture.

The submodules hold the code; this package re-exports their names for convenience."""
from helmet.detection.settings import (  # noqa: F401
    PROJECT, MODEL_PATH, FACE_MODEL_PATH, MAX_DISPLAY_ZOOM, HEAD_ZOOM_FRACTION, RIDER_ZOOM_FRACTION,
    MAX_FOCUS_TARGETS, FACE_MISS_GRACE, CAMERA_WIDTH, CAMERA_HEIGHT, INFERENCE_SIZE, DETECTION_CONFIDENCE,
    ZOOM_CONFIDENCE, CONFIRMATION_FRAMES, FOCUS_FRAME_LIMIT, CAPTURE_COOLDOWN, FACE_EVERY, MAX_HEAD_FRACTION,
    EXPECTED_CLASSES, FULL_FRAME_THRESHOLDS, OBJECT_CONFIDENCE, calibrated_full_frame,
)
from helmet.detection.thresholds import (  # noqa: F401
    model_digest, load_thresholds, load_zoom_threshold,
)
from helmet.detection.model import (  # noqa: F401
    pick_device, DEVICE, run_model, read_detections, detect_faces, reset_tracks,
)
from helmet.detection.focus import (  # noqa: F401
    too_close, CaptureState, EventConfirmation, zoom_targets, same_focus, focus_target, target_key,
    event_track_keys, meets_detection_threshold, should_save_detection, should_save_event, belongs_to_focus,
    visible_detections, zoom_region, adaptive_zoom, draw_detections, face_targets,
)
from helmet.detection.pipeline import (  # noqa: F401
    SourcePipeline,
)
from helmet.detection.runner import (  # noqa: F401
    run_detector, main,
)
