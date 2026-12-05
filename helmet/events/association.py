"""Local event storage: SQLite index, evidence files, review, retention, export, audit, settings."""

import math
import cv2



def _center(box):
    x1, y1, x2, y2 = box["box"]
    return (x1 + x2) / 2, (y1 + y2) / 2


def _area(box):
    x1, y1, x2, y2 = box["box"]
    return max(1, x2 - x1) * max(1, y2 - y1)


def _inside(point, box):
    x1, y1, x2, y2 = box["box"]
    return x1 <= point[0] <= x2 and y1 <= point[1] <= y2


def _distance(a, b):
    return math.dist(_center(a), _center(b))


def associate_objects(no_helmet, detections):
    """Suggest only unambiguous overlapping rider/vehicle/plate boxes."""
    # Geometry cannot establish plate ownership; crossings still need human review.
    riders = [item for item in detections if item["class_name"] == "rider"]
    bikes = [item for item in detections if item["class_name"] == "bike"]
    plates = [item for item in detections if item["class_name"] == "number-plate"]
    point = _center(no_helmet)

    containing = [item for item in riders if _inside(point, item)]
    rider = containing[0] if len(containing) == 1 else None

    if rider is None:
        return {"rider": None, "bike": None, "plate": None}

    nearby = [item for item in bikes
              if _distance(rider, item) / math.sqrt(_area(rider)) <= 1.25
              and max(rider["box"][0], item["box"][0]) < min(rider["box"][2], item["box"][2])
              and max(rider["box"][1], item["box"][1]) < min(rider["box"][3], item["box"][3])]
    bike = nearby[0] if len(nearby) == 1 else None
    if bike:
        contained_plates = [item for item in plates if _inside(_center(item), bike)]
    else:
        # The bike box is often missed; a plate just below/inside the rider box still belongs to that rider.
        x1, y1, x2, y2 = rider["box"]
        below = {"box": [x1, y1, x2, y2 + 0.25 * (y2 - y1)]}
        contained_plates = [item for item in plates if _inside(_center(item), below)]
    plate = contained_plates[0] if len(contained_plates) == 1 else None
    return {"rider": rider, "bike": bike, "plate": plate}


def _crop(frame, box, padding=0.08):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    pad_x, pad_y = (x2 - x1) * padding, (y2 - y1) * padding
    x1, y1 = min(width, max(0, int(x1 - pad_x))), min(height, max(0, int(y1 - pad_y)))
    x2, y2 = min(width, max(0, int(x2 + pad_x))), min(height, max(0, int(y2 + pad_y)))
    return frame[y1:y2, x1:x2]


def blur_regions(frame, boxes):
    """Return a copy of frame with each box strongly blurred (privacy redaction)."""
    output = frame.copy()
    height, width = output.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        region = output[y1:y2, x1:x2]
        kernel = max(15, (max(x2 - x1, y2 - y1) // 3) | 1)
        output[y1:y2, x1:x2] = cv2.GaussianBlur(region, (kernel, kernel), 0)
    return output
