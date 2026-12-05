"""Local event storage: SQLite index, evidence files, review, retention, export, audit, settings."""

from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import cv2

from helmet.events.settings import EVENT_CATEGORIES, PRIVACY_MODE, REVIEW_STATUSES, STORAGE
from helmet.events.association import _crop, blur_regions
from helmet.events.db import _database, _validate_day, _validate_ref, _write_row
from helmet.events.folders import event_folder
from helmet.events.plates import normalize_plate, read_plate_text


def save_event(frame, event_detection, detections, association, ocr=read_plate_text, root=STORAGE,
               confirmation_frames=1, source=None, privacy=None):
    privacy = PRIVACY_MODE if privacy is None else privacy
    now = datetime.now().astimezone()
    day = now.date().isoformat()
    category = "helmet" if event_detection["class_name"] == "helmet" else "no_helmet"
    event_id = "event_" + now.strftime("%H%M%S_%f")
    folder = Path(root) / day / category / event_id

    rider = association["rider"]
    plate = association["plate"]
    bike = association["bike"]
    redacted = {"faces_blurred": 0, "plate_dropped": False}
    if privacy and category == "helmet":
        # Compliant riders are not violations: keep the helmet evidence, drop identifying detail.
        faces = [item["box"] for item in detections if item.get("class_name") == "face"]
        if faces:
            frame = blur_regions(frame, faces)
            redacted["faces_blurred"] = len(faces)
        if plate:
            redacted["plate_dropped"] = True
        plate = None
    person_box = rider["box"] if rider else event_detection["box"]
    person_crop = _crop(frame, person_box, 0.12)
    plate_crop = _crop(frame, plate["box"], 0.15) if plate else None
    context_boxes = [event_detection["box"], person_box]
    if bike:
        context_boxes.append(bike["box"])
    if plate:
        context_boxes.append(plate["box"])
    x1 = min(box[0] for box in context_boxes)
    y1 = min(box[1] for box in context_boxes)
    x2 = max(box[2] for box in context_boxes)
    y2 = max(box[3] for box in context_boxes)
    context = _crop(frame, [x1, y1, x2, y2], 0.12)
    if not person_crop.size or not context.size:
        raise ValueError("Detection is outside the image")
    plate_text = ocr(plate_crop) if plate_crop is not None and plate_crop.size else ""
    plate_text, plate_valid = normalize_plate(plate_text) if plate_text else ("", False)

    def summary(item):
        if not item:
            return None
        summary = {key: item.get(key) for key in ("class_name", "confidence", "track_id", "box")}
        if item.get("zoomed"):
            summary["zoomed"] = True  # caught by auto-zoom on a distant rider
        return summary

    metadata = {
        "id": event_id,
        "date": day,
        "timestamp": now.isoformat(timespec="seconds"),
        "source": source or {"type": "camera"},
        "status": "needs_review",
        "category": category,
        "confirmation_frames": confirmation_frames,
        "association_status": "suggested" if plate else "unmatched",
        "detections": [summary(item) for item in detections],
        "event_detection": summary(event_detection),
        "helmet": summary(event_detection) if category == "helmet" else None,
        "no_helmet": summary(event_detection) if category == "no_helmet" else None,
        "rider": summary(rider),
        "bike": summary(bike),
        "plate": summary(plate),
        "plate_text": plate_text,
        "plate_format_valid": plate_valid,
        "ocr_engine": "tesseract" if plate_text else "not available or no text read",
        "privacy": redacted,
        "files": {
            "person": "person.jpg",
            "event": "event.jpg",
            "plate": "plate.jpg" if plate_crop is not None and plate_crop.size else None,
        },
    }
    folder.mkdir(parents=True, exist_ok=False)
    try:
        if not cv2.imwrite(str(folder / "person.jpg"), person_crop) or not cv2.imwrite(str(folder / "event.jpg"), context):
            raise OSError("Could not save event images")
        if plate_crop is not None and plate_crop.size and not cv2.imwrite(str(folder / "plate.jpg"), plate_crop):
            raise OSError("Could not save plate crop")
        (folder / "event.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        with _database(root) as connection:
            _write_row(connection, metadata)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return metadata


def list_events(day, root=STORAGE):
    _validate_day(day)
    with _database(root) as connection:
        rows = connection.execute(
            "SELECT data FROM events WHERE date=? ORDER BY timestamp DESC", (day,)
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


def _filters(start=None, end=None, category=None, status=None, q=None, camera=None):
    clauses, params = [], []
    if start:
        clauses.append("date >= ?")
        params.append(_validate_day(start))
    if end:
        clauses.append("date <= ?")
        params.append(_validate_day(end))
    if category:
        if category not in EVENT_CATEGORIES:
            raise ValueError("Invalid category")
        clauses.append("category = ?")
        params.append(category)
    if status:
        if status not in REVIEW_STATUSES:
            raise ValueError("Invalid review status")
        clauses.append("status = ?")
        params.append(status)
    if camera:
        clauses.append("camera = ?")
        params.append(str(camera)[:120])
    if q:
        needle = re.sub(r"[^A-Za-z0-9_]", "", str(q))[:32].upper()
        if needle:
            clauses.append("(plate_text LIKE ? OR UPPER(id) LIKE ?)")
            params += [f"%{needle}%", f"%{needle}%"]
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def query_events(root=STORAGE, start=None, end=None, category=None, status=None, q=None, camera=None,
                 limit=100, offset=0):
    """Filtered, paginated event list (newest first) and the total match count."""
    where, params = _filters(start, end, category, status, q, camera)
    limit = max(1, min(int(limit), 5000))
    offset = max(0, int(offset))
    with _database(root) as connection:
        total = connection.execute(f"SELECT COUNT(*) FROM events{where}", params).fetchone()[0]
        rows = connection.execute(f"SELECT data FROM events{where} ORDER BY timestamp DESC, id DESC LIMIT ? OFFSET ?",
                                  params + [limit, offset]).fetchall()
    return [json.loads(row[0]) for row in rows], total


def event_stats(root=STORAGE, start=None, end=None, camera=None):
    """Per-day counts by category and review status, for charts and reports."""
    where, params = _filters(start, end, camera=camera)
    with _database(root) as connection:
        rows = connection.execute(
            f"SELECT date, category, status, COUNT(*) FROM events{where} GROUP BY date, category, status ORDER BY date",
            params).fetchall()
        cameras = [row[0] for row in connection.execute("SELECT DISTINCT camera FROM events ORDER BY camera")]
    days, totals = {}, {"events": 0, "helmet": 0, "no_helmet": 0,
                        "needs_review": 0, "confirmed": 0, "false_positive": 0}
    for day, category, status, count in rows:
        bucket = days.setdefault(day, {"date": day, "events": 0, "helmet": 0, "no_helmet": 0,
                                       "needs_review": 0, "confirmed": 0, "false_positive": 0})
        for target in (bucket, totals):
            target["events"] += count
            target[category or "no_helmet"] = target.get(category or "no_helmet", 0) + count
            target[status or "needs_review"] = target.get(status or "needs_review", 0) + count
    reviewed = totals["confirmed"] + totals["false_positive"]
    totals["false_positive_rate"] = round(totals["false_positive"] / reviewed, 4) if reviewed else None
    return {"days": list(days.values()), "totals": totals, "cameras": cameras}


def repeat_offenders(root=STORAGE, start=None, end=None, camera=None, min_count=2, limit=50):
    """No-helmet events grouped by plate text (false positives excluded), most frequent first."""
    where, params = _filters(start, end, "no_helmet", None, None, camera)
    where += (" AND " if where else " WHERE ") + "status != 'false_positive' AND plate_text != ''"
    with _database(root) as connection:
        rows = connection.execute(
            f"SELECT plate_text, COUNT(*), SUM(status = 'confirmed'), MIN(timestamp), MAX(timestamp), "
            f"GROUP_CONCAT(DISTINCT camera) FROM events{where} GROUP BY plate_text HAVING COUNT(*) >= ? "
            f"ORDER BY COUNT(*) DESC, MAX(timestamp) DESC LIMIT ?",
            params + [max(1, int(min_count)), max(1, min(int(limit), 500))]).fetchall()
        result = []
        for plate, count, confirmed, first, last, cameras in rows:
            latest = connection.execute(
                f"SELECT date, id FROM events{where} AND plate_text = ? ORDER BY timestamp DESC, id DESC LIMIT 1",
                params + [plate]).fetchone()
            result.append({"plate_text": plate, "events": count, "confirmed": confirmed or 0,
                           "first_seen": first, "last_seen": last,
                           "cameras": sorted(filter(None, (cameras or "").split(","))),
                           "latest": {"date": latest[0], "id": latest[1]} if latest else None})
    return result


def get_event(day, event_id, root=STORAGE):
    _validate_ref(day, event_id)
    with _database(root) as connection:
        row = connection.execute("SELECT data FROM events WHERE date=? AND id=?", (day, event_id)).fetchone()
    if not row:
        raise FileNotFoundError(event_id)
    return json.loads(row[0])


def update_review(day, event_id, status, plate_text="", root=STORAGE):
    if not all(isinstance(value, str) for value in (day, event_id, status, plate_text)):
        raise ValueError("Review fields must be text")
    _validate_ref(day, event_id)
    if status not in REVIEW_STATUSES:
        raise ValueError("Invalid review status")
    root = Path(root)
    data = get_event(day, event_id, root)
    folder = event_folder(root, day, event_id, data.get("category"))
    path = folder / "event.json"
    data["status"] = status
    data["association_status"] = (
        "rejected" if status == "false_positive" else
        "confirmed" if status == "confirmed" and data.get("plate") else
        "suggested" if data.get("plate") else "unmatched"
    )
    data["plate_text"] = re.sub(r"[^A-Z0-9]", "", plate_text.upper())[:16]
    data["plate_format_valid"] = normalize_plate(data["plate_text"])[1] if data["plate_text"] else False
    data["reviewed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    if folder.is_dir():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)
    with _database(root) as connection:
        _write_row(connection, data)
    return data


def delete_event(day, event_id, root=STORAGE):
    _validate_ref(day, event_id)
    root = Path(root)
    data = get_event(day, event_id, root)
    folder = event_folder(root, day, event_id, data.get("category"))
    if folder.is_symlink():
        raise ValueError("Invalid event path")
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=False)
    with _database(root) as connection:
        connection.execute("DELETE FROM events WHERE date=? AND id=?", (day, event_id))
    return True


def bulk_apply(items, action, root=STORAGE, status=None):
    """Apply review/delete to many {date,id} items; returns per-item results without stopping on errors."""
    if action not in {"review", "delete"}:
        raise ValueError("Invalid bulk action")
    if not isinstance(items, list) or not 0 < len(items) <= 500:
        raise ValueError("Choose between 1 and 500 events")
    results = []
    for item in items:
        try:
            day, event_id = item["date"], item["id"]
            if action == "delete":
                delete_event(day, event_id, root)
            else:
                current = get_event(day, event_id, root)
                update_review(day, event_id, status, current.get("plate_text") or "", root)
            results.append({"date": day, "id": event_id, "ok": True})
        except (ValueError, KeyError, TypeError, FileNotFoundError, OSError) as exc:
            results.append({"date": item.get("date") if isinstance(item, dict) else None,
                            "id": item.get("id") if isinstance(item, dict) else None,
                            "ok": False, "error": str(exc) or type(exc).__name__})
    return results
