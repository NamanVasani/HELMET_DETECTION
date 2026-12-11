"""General CCTV object detection with a free pretrained COCO model (optional, off by default).

Turn on with HELMET_CCTV_OBJECTS=1. Weights (default yolo11n.pt, override with HELMET_CCTV_MODEL)
are downloaded by ultralytics on first use and are never committed.
Note: COCO has no auto-rickshaw class, so auto-rickshaws are usually reported as "car" or
"motorcycle" (or missed) until a custom model is trained.
"""
import os
import threading

ENV_FLAG = "HELMET_CCTV_OBJECTS"
MODEL_NAME = os.environ.get("HELMET_CCTV_MODEL", "yolo11n.pt")

# CCTV-relevant COCO classes (COCO id -> name). "cow" is the only cattle class COCO has.
CCTV_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
    15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    24: "backpack", 26: "handbag", 28: "suitcase",
}
NAME_TO_ID = {name: index for index, name in CCTV_CLASSES.items()}
OBJECT_COLOR = (255, 0, 255)  # magenta (BGR): distinct from every helmet-model colour


def enabled():
    return os.environ.get(ENV_FLAG, "").strip().lower() in {"1", "true", "yes", "on"}


def _class_ids(classes):
    """Accept names or COCO ids; None means every CCTV class. Unknown names (e.g. auto-rickshaw) are skipped."""
    if classes is None:
        return sorted(CCTV_CLASSES)
    ids = set()
    for item in classes:
        if isinstance(item, int):
            ids.add(item)
        elif item in NAME_TO_ID:
            ids.add(NAME_TO_ID[item])
    return sorted(ids)


def _parse(result, names):
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.tolist()
    ids = boxes.id.tolist() if getattr(boxes, "id", None) is not None else [None] * len(xyxy)
    out = []
    for box, conf, label, track in zip(xyxy, boxes.conf.tolist(), boxes.cls.tolist(), ids, strict=True):
        label = int(label)
        out.append({
            "class_name": str(names.get(label, CCTV_CLASSES.get(label, label))),
            "confidence": round(float(conf), 3),
            "bbox": [int(round(v)) for v in box],
            "track_id": None if track is None else int(track),
        })
    return out


class ObjectDetector:
    """One detector per video source so ByteTrack ids from different cameras never mix."""

    def __init__(self, model=None, model_name=MODEL_NAME, track=True):
        self._model, self.model_name, self.track = model, model_name, track
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            from ultralytics import YOLO  # lazy: nothing loads or downloads unless the feature is used
            self._model = YOLO(self.model_name)
        return self._model

    def detect(self, frame, classes=None, conf=0.35):
        ids = _class_ids(classes)
        if not ids:
            return []
        with self._lock:
            model = self.model
            kwargs = dict(conf=conf, classes=ids, verbose=False)
            if self.track:
                result = model.track(frame, persist=True, tracker="bytetrack.yaml", **kwargs)[0]
            else:
                result = model.predict(frame, **kwargs)[0]
        names = getattr(result, "names", None) or getattr(model, "names", None) or {}
        if not isinstance(names, dict):
            names = dict(enumerate(names))
        return _parse(result, names)


_default = None
_default_lock = threading.Lock()


def detect_objects(frame, classes=None, conf=0.35, detector=None):
    """Detect CCTV objects: [{"class_name", "confidence", "bbox": [x1, y1, x2, y2], "track_id" (or None)}]."""
    global _default
    if detector is None:
        with _default_lock:
            if _default is None:
                _default = ObjectDetector()
            detector = _default
    return detector.detect(frame, classes=classes, conf=conf)


def draw_objects(frame, objects):
    """Thin magenta boxes with the label under the box, so helmet labels above boxes stay readable."""
    import cv2
    for item in objects:
        x1, y1, x2, y2 = item["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), OBJECT_COLOR, 1)
        label = f"{item['class_name']} {item['confidence']:.2f}"
        if item.get("track_id") is not None:
            label += f" #{item['track_id']}"
        cv2.putText(frame, label, (x1, min(frame.shape[0] - 4, y2 + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, OBJECT_COLOR, 1)
    return frame
