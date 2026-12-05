"""Local event storage: SQLite index, evidence files, review, retention, export, audit, settings."""

import json
from pathlib import Path
import shutil

from helmet.events.settings import EVENT_CATEGORIES, STORAGE
from helmet.events.db import _database, _write_row


def event_folder(root, day, event_id, category=None):
    """Resolve current categorized folders while retaining old saved event paths."""
    root = Path(root)
    date_folder = root / day
    if root.is_symlink() or date_folder.is_symlink():
        raise ValueError("Invalid event path")
    legacy = date_folder / event_id
    if legacy.is_symlink():
        raise ValueError("Invalid event path")
    if legacy.is_dir():
        return legacy
    if category in EVENT_CATEGORIES:
        category_folder = date_folder / category
        candidate = category_folder / event_id
        if category_folder.is_symlink() or candidate.is_symlink():
            raise ValueError("Invalid event path")
        return candidate
    for candidate in (root / day / name / event_id for name in EVENT_CATEGORIES):
        if candidate.parent.is_symlink() or candidate.is_symlink():
            raise ValueError("Invalid event path")
        if candidate.is_dir():
            return candidate
    return root / day / "no_helmet" / event_id


def migrate_event_categories(root=STORAGE):
    """Move legacy captures into their date/category folders and label their records."""
    root = Path(root)
    moved = 0
    with _database(root) as connection:
        rows = connection.execute("SELECT date, id, data FROM events").fetchall()
        for day, event_id, raw_data in rows:
            data = json.loads(raw_data)
            detection = data.get("event_detection") or data.get("helmet") or data.get("no_helmet") or {}
            category = data.get("category")
            if category not in EVENT_CATEGORIES:
                category = "helmet" if detection.get("class_name") == "helmet" else "no_helmet"
            legacy = root / day / event_id
            category_folder = root / day / category
            target = category_folder / event_id
            if (root / day).is_symlink() or category_folder.is_symlink() or legacy.is_symlink() or target.is_symlink():
                continue
            if legacy.is_dir() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(legacy), str(target))
                moved += 1
            if not target.is_dir():
                continue
            if data.get("category") == category and (target / "event.json").is_file():
                continue
            data["category"] = category
            data["event_detection"] = detection or None
            temporary = (target / "event.json").with_suffix(".tmp")
            temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
            temporary.replace(target / "event.json")
            _write_row(connection, data)
    return moved
