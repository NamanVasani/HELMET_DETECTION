"""Local event storage: SQLite index, evidence files, review, retention, export, audit, settings."""

import csv
import io
from pathlib import Path
import zipfile

from helmet.events.folders import event_folder


EXPORT_FIELDS = ["date", "time", "id", "category", "status", "camera", "source_type", "video_filename",
                 "video_position_seconds", "confidence", "plate_text", "plate_format_valid",
                 "association_status", "rider_track", "bike_track", "reviewed_at"]


def _export_row(event):
    detection = event.get("event_detection") or event.get("helmet") or event.get("no_helmet") or {}
    source = event.get("source") or {}
    timestamp = event.get("timestamp") or ""
    value = {
        "date": event.get("date"), "time": timestamp[11:19], "id": event.get("id"),
        "category": event.get("category"), "status": event.get("status"),
        "camera": source.get("camera") or source.get("type") or "", "source_type": source.get("type", ""),
        "video_filename": source.get("filename", ""), "video_position_seconds": source.get("position_seconds", ""),
        "confidence": round(detection["confidence"], 4) if isinstance(detection.get("confidence"), (int, float)) else "",
        "plate_text": event.get("plate_text", ""), "plate_format_valid": event.get("plate_format_valid", ""),
        "association_status": event.get("association_status", ""),
        "rider_track": (event.get("rider") or {}).get("track_id", ""),
        "bike_track": (event.get("bike") or {}).get("track_id", ""),
        "reviewed_at": event.get("reviewed_at", ""),
    }
    # Neutralise spreadsheet formula injection from free-text fields.
    return {key: ("'" + val if isinstance(val, str) and val[:1] in "=+-@" else val) for key, val in value.items()}


def export_csv(events):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_FIELDS)
    writer.writeheader()
    for event in events:
        writer.writerow(_export_row(event))
    return buffer.getvalue()


def export_zip(events, root, fileobj):
    """Write events.csv plus each event's evidence folder into a ZIP archive."""
    root = Path(root)
    with zipfile.ZipFile(fileobj, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("events.csv", export_csv(events))
        for event in events:
            try:
                folder = event_folder(root, event["date"], event["id"], event.get("category"))
            except ValueError:
                continue
            if not folder.is_dir():
                continue
            for name in ("person.jpg", "event.jpg", "plate.jpg", "event.json"):
                path = folder / name
                if path.is_file() and not path.is_symlink():
                    archive.write(path, f"{event['date']}/{event.get('category')}/{event['id']}/{name}")
    return fileobj


# --------------------------------------------------------------------------- audit and settings
