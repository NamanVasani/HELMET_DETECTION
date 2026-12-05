"""Event storage settings: storage folder, retention, privacy mode, Tesseract location."""

import os
from pathlib import Path
import re
import shutil



from helmet.paths import ROOT
STORAGE = Path(os.environ.get("HELMET_STORAGE", ROOT / "storage")).resolve()
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
EVENT_RE = re.compile(r"event_[\w-]{1,80}\Z")
EVENT_CATEGORIES = {"helmet", "no_helmet"}
REVIEW_STATUSES = ("needs_review", "confirmed", "false_positive")


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# 0 disables automatic deletion. Confirmed events are kept unless HELMET_KEEP_CONFIRMED=0.
RETENTION_DAYS = _env_int("HELMET_RETENTION_DAYS", 30)
KEEP_CONFIRMED = os.environ.get("HELMET_KEEP_CONFIRMED", "1") != "0"
# Privacy mode: blur faces and drop plate evidence for riders who are wearing a helmet.
PRIVACY_MODE = os.environ.get("HELMET_PRIVACY", "1") != "0"
TESSERACT = shutil.which("tesseract") or next(
    (path for path in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract") if Path(path).is_file()),
    None,
)
SCHEMA_VERSION = "2"
