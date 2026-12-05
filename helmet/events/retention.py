"""Local event storage: SQLite index, evidence files, review, retention, export, audit, settings."""

from datetime import date, timedelta
import json
from pathlib import Path
import shutil
import sqlite3

from helmet.events.settings import DATE_RE, EVENT_CATEGORIES, EVENT_RE, KEEP_CONFIRMED, RETENTION_DAYS, STORAGE
from helmet.events.db import _database, _validate_ref, _write_row
from helmet.events.folders import event_folder, migrate_event_categories


def _event_dirs(date_folder):
    for path in date_folder.iterdir():
        if path.is_symlink():
            continue
        if path.is_dir() and EVENT_RE.fullmatch(path.name):
            yield path
        elif path.is_dir() and path.name in EVENT_CATEGORIES:
            yield from (child for child in path.iterdir()
                        if child.is_dir() and not child.is_symlink() and EVENT_RE.fullmatch(child.name))


def clean_expired_events(root=STORAGE, today=None, retention_days=None, keep_confirmed=None):
    """Remove dated evidence older than retention; keep confirmed events and unknown files.

    Returns the number of date folders removed completely.
    """
    root = Path(root)
    today = today or date.today()
    retention_days = RETENTION_DAYS if retention_days is None else retention_days
    keep_confirmed = KEEP_CONFIRMED if keep_confirmed is None else keep_confirmed
    if not root.is_dir() or root.is_symlink():
        return 0
    if retention_days <= 0:
        migrate_event_categories(root)
        return 0
    cutoff = (today - timedelta(days=retention_days)).isoformat()
    kept = set()
    database = root / "events.db"
    if keep_confirmed and database.is_file() and not database.is_symlink():
        with _database(root) as connection:
            kept = {(day, event_id) for day, event_id in connection.execute(
                "SELECT date, id FROM events WHERE date < ? AND status = 'confirmed'", (cutoff,))}
    removed = 0
    for folder in root.iterdir():
        if folder.is_symlink() or not folder.is_dir() or not DATE_RE.fullmatch(folder.name):
            continue
        try:
            age = (today - date.fromisoformat(folder.name)).days
        except ValueError:
            continue
        if age <= retention_days:
            continue
        keep_here = {event_id for day, event_id in kept if day == folder.name}
        if not keep_here:
            shutil.rmtree(folder)
            removed += 1
            continue
        for event_dir in list(_event_dirs(folder)):
            if event_dir.name not in keep_here:
                shutil.rmtree(event_dir)
    if database.is_file() and not database.is_symlink():
        with _database(root) as connection:
            if keep_confirmed:
                connection.execute("DELETE FROM events WHERE date < ? AND status != 'confirmed'", (cutoff,))
            else:
                connection.execute("DELETE FROM events WHERE date < ?", (cutoff,))
    migrate_event_categories(root)
    return removed


def import_storage(source, root=STORAGE):
    """Merge events from another storage folder (e.g. a backup). Existing events are never overwritten."""
    source, root = Path(source).resolve(), Path(root).resolve()
    if source == root:
        raise ValueError("Source and destination are the same storage")
    if not (source / "events.db").is_file():
        raise ValueError("Source has no events.db")
    imported = 0
    connection = sqlite3.connect(f"file:{source / 'events.db'}?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT data FROM events").fetchall()
    finally:
        connection.close()
    for raw, in rows:
        data = json.loads(raw)
        day, event_id = data["date"], data["id"]
        _validate_ref(day, event_id)
        origin = event_folder(source, day, event_id, data.get("category"))
        category = data.get("category") if data.get("category") in EVENT_CATEGORIES else origin.parent.name
        if category not in EVENT_CATEGORIES:
            category = "no_helmet"
        data["category"] = category
        target = root / day / category / event_id
        with _database(root) as db:
            if db.execute("SELECT 1 FROM events WHERE date=? AND id=?", (day, event_id)).fetchone():
                continue
        if origin.is_dir() and not target.exists():
            shutil.copytree(origin, target)
        with _database(root) as db:
            _write_row(db, data, replace=False)
        imported += 1
    return imported
