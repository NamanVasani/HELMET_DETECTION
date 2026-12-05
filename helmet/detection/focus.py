"""Focus and zoom logic: which rider to zoom on, confirmation across frames, drawing boxes."""

import cv2

from helmet.detection.settings import (
    CAPTURE_COOLDOWN, CONFIRMATION_FRAMES, DETECTION_CONFIDENCE, FACE_MISS_GRACE, FOCUS_FRAME_LIMIT,
    FULL_FRAME_THRESHOLDS, HEAD_ZOOM_FRACTION, MAX_DISPLAY_ZOOM, MAX_FOCUS_TARGETS, MAX_HEAD_FRACTION,
    RIDER_ZOOM_FRACTION, ZOOM_CONFIDENCE,
)


def too_close(detection, frame_height):
    """True if a head box fills more of the frame than the model can judge reliably."""
    if MAX_HEAD_FRACTION <= 0 or detection.get("zoomed"):
        return False
    return (detection["box"][3] - detection["box"][1]) > MAX_HEAD_FRACTION * frame_height


class CaptureState:
    """Give zoom targets a bounded turn without controlling other captures."""
    def __init__(self):
        self.current = None
        self.started = 0
        self.recent = []
        self.deferred = []

    def select(self, detections, frame_number, now):
        self.recent = [(item, when) for item, when in self.recent if now - when < CAPTURE_COOLDOWN]
        self.deferred = [(item, when) for item, when in self.deferred if now - when < 5]
        # shortcut: spatial cooldown limits track-ID churn; crossing people still need human review.
        captured = [dict(item, track_id=None) for item, _ in self.recent]
        candidates = zoom_targets(detections, captured + [item for item, _ in self.deferred])
        matched = next((item for item in candidates if self.current and same_focus(item, self.current)), None)
        if matched and frame_number - self.started < FOCUS_FRAME_LIMIT:
            self.current = matched
            return matched
        if matched:
            self.deferred.append((matched, now))
            candidates = zoom_targets(detections, captured + [item for item, _ in self.deferred])
        self.current = candidates[0] if candidates else None
        self.started = frame_number
        return self.current

    def saved(self, now):
        self.recent.append((dict(self.current), now))
        self.current = None


class EventConfirmation:
    """Confirm every visible track independently; zoom selection must not block capture."""
    def __init__(self):
        self.pending = []
        self.recent = []

    def update(self, candidates, now):
        self.recent = [(target, keys, when) for target, keys, when in self.recent if now - when < CAPTURE_COOLDOWN]
        pending, ready = [], []
        for detection, association in sorted(candidates, key=lambda item: item[0]["confidence"], reverse=True):
            target = association.get("rider") or detection
            keys = event_track_keys(detection, association)
            if any(keys & item["keys"] or same_focus(target, item["target"]) for item in pending):
                continue
            previous = next((item for item in self.pending
                             if keys & item["keys"] or same_focus(target, item["target"])), None)
            agreements = previous["agreements"] + 1 if previous and previous["label"] == detection["class_name"] else 1
            pending.append({"target": target, "keys": keys, "label": detection["class_name"], "agreements": agreements})
            if agreements >= CONFIRMATION_FRAMES and not any(
                keys & saved_keys or same_focus(target, item) for item, saved_keys, _ in self.recent
            ):
                ready.append((detection, association))
        self.pending = pending
        return ready

    def saved(self, detection, association, now):
        # shortcut: untracked heads still use overlap; persistent identity needs independent video validation.
        self.recent.append((dict(association.get("rider") or detection), event_track_keys(detection, association), now))


def zoom_targets(detections, captured=()):
    """Keep a face centered when present; otherwise use rider/head detections."""
    targets = []
    for classes in ({"face"}, {"rider"}, {"helmet", "no-helmet"}):
        targets = [item for item in detections if item["class_name"] in classes
                   and not any(same_focus(item, previous) for previous in captured)]
        if targets:
            break
    return sorted(targets, key=lambda item: (item.get("track_id") is None,
                                              item.get("track_id") or 0,
                                              item["box"][0]))[:MAX_FOCUS_TARGETS]


def same_focus(first, second):
    # shortcut: overlap approximates face identity; upgrade to persistent face tracking if movement causes recaptures.
    if first.get("track_id") is not None and second.get("track_id") is not None:
        return first["track_id"] == second["track_id"]
    ax1, ay1, ax2, ay2 = first["box"]
    bx1, by1, bx2, by2 = second["box"]
    overlap = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    smaller_area = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
    return smaller_area > 0 and overlap / smaller_area >= 0.5


def focus_target(detections, captured=()):
    targets = zoom_targets(detections, captured)
    return targets[0] if targets else None


def target_key(item):
    if item.get("track_id") is not None:
        return ("track", item["track_id"])
    return ("box", tuple(round(value / 32) for value in item["box"]))


def event_track_keys(event_detection, association, target=None):
    keys = {target_key(event_detection)}
    if association["rider"]:
        keys.add(target_key(association["rider"]))
    if target:
        keys.add(target_key(target))
    return keys


def meets_detection_threshold(detection):
    threshold = ZOOM_CONFIDENCE if detection.get("zoomed") else \
        FULL_FRAME_THRESHOLDS.get(detection.get("class_name"), DETECTION_CONFIDENCE)
    return detection["confidence"] >= threshold


def should_save_detection(detection):
    return meets_detection_threshold(detection)


def should_save_event(detection, association, saved_tracks, target=None):
    if not should_save_detection(detection):
        return False
    return not saved_tracks.intersection(event_track_keys(detection, association, target))


def belongs_to_focus(association, target, detection=None):
    rider = association.get("rider")
    if not target:
        return False
    if rider and target["class_name"] == "rider" and target.get("track_id") is not None:
        return rider.get("track_id") == target["track_id"]
    if rider:
        x1, y1, x2, y2 = rider["box"]
    elif detection:
        x1, y1, x2, y2 = target["box"]
        if target["class_name"] == "face":
            width, height = x2 - x1, y2 - y1
            # Helmet boxes sit above faces; allow a small head-sized region around the focused face.
            x1, x2 = x1 - width * 0.75, x2 + width * 0.75
            y1, y2 = y1 - height * 1.5, y2 + height * 0.4
            dx1, dy1, dx2, dy2 = detection["box"]
            center_x, center_y = (dx1 + dx2) / 2, (dy1 + dy2) / 2
            return x1 <= center_x <= x2 and y1 <= center_y <= y2
        elif target["class_name"] in {"helmet", "no-helmet"}:
            return target_key(detection) == target_key(target)
    else:
        return target["class_name"] == "rider"
    tx1, ty1, tx2, ty2 = target["box"]
    if not rider and target["class_name"] in {"helmet", "no-helmet"}:
        return target_key(detection or target) == target_key(target)
    center_x, center_y = (tx1 + tx2) / 2, (ty1 + ty2) / 2
    return x1 <= center_x <= x2 and y1 <= center_y <= y2


def visible_detections(detections):
    return [item for item in detections
            if item["class_name"] not in {"helmet", "no-helmet"}
            or meets_detection_threshold(item)]


def zoom_region(frame, detections, target=None):
    """Return an enlarged crop and its full-frame mapping for a selected person."""
    height, width = frame.shape[:2]
    if target is None:
        targets = zoom_targets(detections)
        target = min(targets, key=lambda item:
                      (item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1])) if targets else None
    if not target:
        return frame, None

    x1, y1, x2, y2 = target["box"]
    if target["class_name"] == "face":
        y1 -= int((y2 - y1) * 1.2)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)
    box_height = y2 - y1
    if box_height <= 0:
        return frame, None
    fraction = RIDER_ZOOM_FRACTION if target["class_name"] == "rider" else HEAD_ZOOM_FRACTION
    zoom = min(MAX_DISPLAY_ZOOM, max(1.0, fraction * height / max(box_height, 1)))
    if zoom <= 1.05:
        return frame, None

    crop_width, crop_height = int(width / zoom), int(height / zoom)
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
    left = min(max(center_x - crop_width // 2, 0), width - crop_width)
    top = min(max(center_y - crop_height // 2, 0), height - crop_height)
    crop = frame[top:top + crop_height, left:left + crop_width]
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR), (left, top, zoom)


def adaptive_zoom(frame, detections, target=None):
    """Zoom the preview toward the currently selected detection."""
    return zoom_region(frame, detections, target)[0]


def draw_detections(frame, detections):
    colors = {"helmet": (60, 210, 120), "no-helmet": (60, 60, 240),
              "number-plate": (240, 180, 60), "rider": (255, 210, 40), "bike": (200, 100, 240),
              "face": (255, 120, 40)}
    for item in detections:
        x1, y1, x2, y2 = item["box"]
        color = colors.get(item["class_name"], (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = item["class_name"] if item.get("confidence") is None else f"{item['class_name']} {item['confidence']:.2f}"
        cv2.putText(frame, label,
                    (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame


def face_targets(current, previous, missed_frames):
    if current:
        return current, current, 0
    missed_frames += 1
    return (previous if missed_frames <= FACE_MISS_GRACE else []), previous, missed_frames
