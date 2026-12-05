"""Local event storage: SQLite index, evidence files, review, retention, export, audit, settings."""

from contextlib import contextmanager
from datetime import date, datetime
import json
import logging
from pathlib import Path
import sqlite3
import threading

from helmet.events.settings import DATE_RE, EVENT_CATEGORIES, EVENT_RE, SCHEMA_VERSION, STORAGE


_initialized = set()
_init_lock = threading.Lock()


def _row_values(data):
    detection = data.get("event_detection") or data.get("helmet") or data.get("no_helmet") or {}
    source = data.get("source") or {}
    return {
        "date": data["date"], "id": data["id"], "timestamp": data["timestamp"],
        "status": data.get("status", "needs_review"),
        "data": json.dumps(data),
        "category": data.get("category") or ("helmet" if detection.get("class_name") == "helmet" else "no_helmet"),
        "camera": str(source.get("camera") or source.get("type") or "unknown"),
        "plate_text": data.get("plate_text") or "",
        "confidence": detection.get("confidence"),
    }


def _write_row(connection, data, replace=True):
    values = _row_values(data)
    verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
    connection.execute(
        f"{verb} INTO events (date, id, timestamp, status, data, category, camera, plate_text, confidence) "
        "VALUES (:date, :id, :timestamp, :status, :data, :category, :camera, :plate_text, :confidence)", values)


def _initialize(connection, root):
    connection.execute("CREATE TABLE IF NOT EXISTS events (date TEXT, id TEXT, timestamp TEXT, status TEXT, "
                       "data TEXT, PRIMARY KEY (date, id))")
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(events)")}
    for name, kind in (("category", "TEXT"), ("camera", "TEXT"), ("plate_text", "TEXT"), ("confidence", "REAL")):
        if name not in columns:
            connection.execute(f"ALTER TABLE events ADD COLUMN {name} {kind}")
    connection.executescript("""
        CREATE INDEX IF NOT EXISTS events_by_time ON events (timestamp);
        CREATE INDEX IF NOT EXISTS events_by_status ON events (status, date);
        CREATE INDEX IF NOT EXISTS events_by_category ON events (category, date);
        CREATE TABLE IF NOT EXISTS audit (at TEXT, user TEXT, action TEXT, target TEXT, details TEXT);
        CREATE INDEX IF NOT EXISTS audit_by_time ON audit (at);
        CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password TEXT, role TEXT, created TEXT);
        CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, username TEXT, expires TEXT);
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
    """)
    imported = connection.execute("SELECT value FROM metadata WHERE key='json_imported'").fetchone()
    if not imported:
        paths = set(root.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]/event_*/event.json"))
        for category in EVENT_CATEGORIES:
            paths.update(root.glob(f"[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]/{category}/event_*/event.json"))
        for path in paths:
            try:
                _write_row(connection, json.loads(path.read_text(encoding="utf-8")), replace=False)
            except (OSError, json.JSONDecodeError, KeyError, TypeError):
                continue
        connection.execute("INSERT INTO metadata VALUES ('json_imported', '1')")
    version = connection.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
    if not version or version[0] != SCHEMA_VERSION:
        for raw, in connection.execute("SELECT data FROM events WHERE category IS NULL").fetchall():
            try:
                _write_row(connection, json.loads(raw))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
        connection.execute("INSERT OR REPLACE INTO metadata VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
    connection.commit()


@contextmanager
def _database(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "events.db"
    key = str(path.resolve())
    connection = sqlite3.connect(path, timeout=10)
    try:
        connection.execute("PRAGMA busy_timeout=10000")
        with _init_lock:
            if key not in _initialized or not path.is_file():
                connection.execute("PRAGMA journal_mode=WAL")
                _initialize(connection, root)
                _initialized.add(key)
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _validate_day(day):
    if not isinstance(day, str) or not DATE_RE.fullmatch(day):
        raise ValueError("Invalid date")
    date.fromisoformat(day)
    return day


def _validate_ref(day, event_id):
    if not isinstance(day, str) or not isinstance(event_id, str) or not DATE_RE.fullmatch(day) \
            or not EVENT_RE.fullmatch(event_id):
        raise ValueError("Invalid event path")
    date.fromisoformat(day)


def record_audit(root, user, action, target="", details=None):
    try:
        with _database(root) as connection:
            connection.execute("INSERT INTO audit VALUES (?, ?, ?, ?, ?)", (
                datetime.now().astimezone().isoformat(timespec="seconds"), str(user or "system")[:64],
                str(action)[:64], str(target)[:200], json.dumps(details or {})[:2000]))
    except sqlite3.Error:
        logging.exception("Could not write audit entry")


def list_audit(root=STORAGE, limit=200):
    with _database(root) as connection:
        rows = connection.execute("SELECT at, user, action, target, details FROM audit ORDER BY at DESC, rowid DESC "
                                  "LIMIT ?", (max(1, min(int(limit), 2000)),)).fetchall()
    return [{"at": at, "user": user, "action": action, "target": target, "details": json.loads(details or "{}")}
            for at, user, action, target, details in rows]


def get_setting(root, key, default=None):
    with _database(root) as connection:
        row = connection.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def set_setting(root, key, value):
    with _database(root) as connection:
        connection.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, json.dumps(value)))
    return value
