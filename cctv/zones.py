"""Zones and counting lines for CCTV: pure geometry plus a per-camera tracker that turns tracked detections
into zone_enter / zone_exit / line_cross events. No model or third-party library needed.

Detections use the shared format: {"class_name", "confidence", "bbox": [x1, y1, x2, y2], "track_id"}.
The point used for each object is the bottom-centre of its box (where it touches the ground).
Zone and line points are [x, y] fractions of the frame (0-1), the same as the camera ``zone`` field;
pass ``frame_size=(width, height)`` to ``update`` when boxes are in pixels.
"""

import math
import re

NAME_RE = re.compile(r"[\w .,()#/-]{1,40}\Z")
MAX_ZONES = 10
MAX_LINES = 10
MAX_ZONE_POINTS = 20


# ------------------------------------------------------------------ geometry

def bottom_centre(bbox):
    x1, y1, x2, y2 = (float(value) for value in bbox)
    return ((x1 + x2) / 2, max(y1, y2))


def point_in_polygon(point, polygon):
    """Ray casting. Points exactly on an edge may fall either way; fine for tracking."""
    x, y = point
    inside = False
    count = len(polygon)
    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def side_of_line(point, line):
    """Cross product sign: >0 on one side of A->B, <0 on the other, 0 on the line."""
    (ax, ay), (bx, by) = line
    return (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)


def segments_intersect(p1, p2, q1, q2):
    """True if segment p1-p2 properly crosses or touches segment q1-q2."""
    d1, d2 = side_of_line(q1, (p1, p2)), side_of_line(q2, (p1, p2))
    d3, d4 = side_of_line(p1, (q1, q2)), side_of_line(p2, (q1, q2))
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True

    def on_segment(a, b, c):  # c collinear with a-b: is it between them?
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    return ((d1 == 0 and on_segment(p1, p2, q1)) or (d2 == 0 and on_segment(p1, p2, q2))
            or (d3 == 0 and on_segment(q1, q2, p1)) or (d4 == 0 and on_segment(q1, q2, p2)))


# ------------------------------------------------------------------ validation (stored in camera config)

def _point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("Each point must be [x, y]")
    try:
        x, y = (float(item) for item in value)
    except (TypeError, ValueError):
        raise ValueError("Each point must be [x, y]") from None
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Points must lie inside the picture")
    return [round(x, 4), round(y, 4)]


def _name(value, kind):
    name = str(value or "").strip()
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"{kind} name must be 1-40 letters, numbers, spaces or . , ( ) # / -")
    return name


def validate_areas(areas):
    """{"zones": [{"name", "points": 3-20}], "lines": [{"name", "points": 2}]}; None/empty means none."""
    if not areas:
        return {"zones": [], "lines": []}
    if not isinstance(areas, dict):
        raise ValueError("Zones and lines must be an object")
    zones, lines = areas.get("zones") or [], areas.get("lines") or []
    if not isinstance(zones, list) or not isinstance(lines, list):
        raise ValueError("Zones and lines must be lists")
    if len(zones) > MAX_ZONES or len(lines) > MAX_LINES:
        raise ValueError(f"At most {MAX_ZONES} zones and {MAX_LINES} lines per camera")
    clean = {"zones": [], "lines": []}
    for zone in zones:
        if not isinstance(zone, dict):
            raise ValueError("Invalid zone")
        points = zone.get("points")
        if not isinstance(points, list) or not 3 <= len(points) <= MAX_ZONE_POINTS:
            raise ValueError(f"A zone needs 3 to {MAX_ZONE_POINTS} points")
        clean["zones"].append({"name": _name(zone.get("name"), "Zone"), "points": [_point(p) for p in points]})
    for line in lines:
        if not isinstance(line, dict):
            raise ValueError("Invalid line")
        points = line.get("points")
        if not isinstance(points, list) or len(points) != 2:
            raise ValueError("A line needs exactly 2 points")
        points = [_point(p) for p in points]
        if points[0] == points[1]:
            raise ValueError("A line needs 2 different points")
        clean["lines"].append({"name": _name(line.get("name"), "Line"), "points": points})
    names = [item["name"].lower() for item in clean["zones"] + clean["lines"]]
    if len(set(names)) != len(names):
        raise ValueError("Zone and line names must be unique")
    return clean


# ------------------------------------------------------------------ tracker

class ZoneTracker:
    """Remembers where each track was last seen per camera and reports zone/line events.

    Line direction: "in" when the object moves to the side where side_of_line(point, A->B) > 0 (in image
    coordinates, y down, that is the right-hand side when walking from A to B), "out" for the opposite.
    A track unseen for ``track_ttl`` seconds is forgotten and gets a zone_exit (direction "lost") for each
    zone it was still in.
    """

    def __init__(self, track_ttl=5.0):
        self.track_ttl = float(track_ttl)
        self.areas = {}
        self.tracks = {}
        self.counts = {}

    def set_areas(self, camera_id, areas):
        self.areas[camera_id] = validate_areas(areas)
        self.tracks.pop(camera_id, None)
        self.counts[camera_id] = self._empty_counts(self.areas[camera_id])

    @staticmethod
    def _empty_counts(areas):
        return {"zones": {zone["name"]: {"enter": 0, "exit": 0, "inside": 0} for zone in areas["zones"]},
                "lines": {line["name"]: {"in": 0, "out": 0} for line in areas["lines"]}}

    def get_counts(self, camera_id):
        counts = self.counts.get(camera_id) or {"zones": {}, "lines": {}}
        return {"zones": {k: dict(v) for k, v in counts["zones"].items()},
                "lines": {k: dict(v) for k, v in counts["lines"].items()}}

    def update(self, camera_id, detections, ts, frame_size=None):
        areas = self.areas.get(camera_id)
        if not areas:
            return []
        counts = self.counts[camera_id]
        tracks = self.tracks.setdefault(camera_id, {})
        events = []

        def emit(kind, key, name, track_id, class_name, direction):
            events.append({"type": kind, key: name, "track_id": track_id, "class_name": class_name,
                           "direction": direction, "ts": ts})

        def enter(name, track_id, class_name):
            counts["zones"][name]["enter"] += 1
            counts["zones"][name]["inside"] += 1
            emit("zone_enter", "zone", name, track_id, class_name, "in")

        def leave(name, track_id, class_name, direction="out"):
            counts["zones"][name]["exit"] += 1
            counts["zones"][name]["inside"] -= 1
            emit("zone_exit", "zone", name, track_id, class_name, direction)

        seen = set()
        for detection in detections or []:
            track_id = detection.get("track_id")
            if track_id is None or track_id in seen or not detection.get("bbox"):
                continue
            seen.add(track_id)
            x, y = bottom_centre(detection["bbox"])
            if frame_size:
                x, y = x / frame_size[0], y / frame_size[1]
            point = (x, y)
            class_name = detection.get("class_name")
            inside = {zone["name"] for zone in areas["zones"] if point_in_polygon(point, zone["points"])}
            track = tracks.get(track_id) or {"zones": set(), "sides": {}}
            for name in sorted(inside - track["zones"]):
                enter(name, track_id, class_name)
            for name in sorted(track["zones"] - inside):
                leave(name, track_id, class_name)
            sides = dict(track["sides"])
            for line in areas["lines"]:
                side = side_of_line(point, line["points"])
                if side == 0:
                    continue  # on the line: wait until it is clearly on one side
                previous = sides.get(line["name"])
                if previous and (previous[0] > 0) != (side > 0) \
                        and segments_intersect(previous[1], point, *line["points"]):
                    direction = "in" if side > 0 else "out"
                    counts["lines"][line["name"]][direction] += 1
                    emit("line_cross", "line", line["name"], track_id, class_name, direction)
                sides[line["name"]] = (side, point)
            tracks[track_id] = {"zones": inside, "sides": sides, "seen": ts}

        for track_id in [key for key, track in tracks.items()
                         if key not in seen and ts - track["seen"] > self.track_ttl]:
            for name in sorted(tracks.pop(track_id)["zones"]):
                leave(name, track_id, None, "lost")
        return events


# ------------------------------------------------------------------ drawing

ZONE_COLOR = (80, 200, 80)    # BGR green
LINE_COLOR = (0, 165, 255)    # BGR orange


def in_arrow(line, length=0.04):
    """Start and end (fractions) of a short arrow from the line's middle towards its "in" side."""
    (ax, ay), (bx, by) = line
    dx, dy = bx - ax, by - ay
    size = math.hypot(dx, dy) or 1.0
    mid = ((ax + bx) / 2, (ay + by) / 2)
    return mid, (mid[0] - dy / size * length, mid[1] + dx / size * length)


def draw_areas(frame, areas, counts=None):
    """Draw zones (with enter/inside counts) and lines (with in/out counts and an arrow for "in")."""
    import cv2
    import numpy as np
    height, width = frame.shape[:2]
    counts = counts or {"zones": {}, "lines": {}}

    def px(point):
        return int(point[0] * width), int(point[1] * height)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for zone in areas.get("zones") or []:
        points = [px(point) for point in zone["points"]]
        cv2.polylines(frame, [np.array(points, dtype=np.int32)], True, ZONE_COLOR, 2)
        number = counts["zones"].get(zone["name"]) or {}
        label = f"{zone['name']}: {number.get('inside', 0)} inside, {number.get('enter', 0)} entered"
        cv2.putText(frame, label, (points[0][0], max(14, points[0][1] - 6)), font, 0.5, ZONE_COLOR, 1)
    for line in areas.get("lines") or []:
        a, b = line["points"]
        cv2.line(frame, px(a), px(b), LINE_COLOR, 2)
        start, end = in_arrow((a, b))
        cv2.arrowedLine(frame, px(start), px(end), LINE_COLOR, 2, tipLength=0.4)
        number = counts["lines"].get(line["name"]) or {}
        label = f"{line['name']}: in {number.get('in', 0)} / out {number.get('out', 0)}"
        cv2.putText(frame, label, (px(a)[0], max(14, px(a)[1] - 6)), font, 0.5, LINE_COLOR, 1)
    return frame
