"""After-hours intrusion alerts: per-camera schedules, frame confirmation, cooldown and ntfy.sh phone push.

The core (`IntrusionDetector`) is pure: it takes detections plus injected clocks and says when to alert.
Detections use the shared format: {"class_name", "confidence", "bbox": [x1, y1, x2, y2], "track_id"}.
"""

from datetime import datetime, time as dtime
from pathlib import Path
import re
import time
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_CLASSES = ["person"]
DEFAULTS = {
    "enabled": False,
    "timezone": DEFAULT_TIMEZONE,
    "confirm_frames": 3,          # seen in this many consecutive frames before it counts
    "cooldown_seconds": 300,      # at most one intrusion alert per camera in this window
    "min_confidence": 0.5,
    "cameras": {},                # camera name -> {"enabled", "start", "end", "classes"}
    "ntfy_enabled": False,
    "ntfy_server": "https://ntfy.sh",
    "ntfy_topic": "",
}
TIME_RE = re.compile(r"([01]\d|2[0-3]):[0-5]\d\Z")
TOPIC_RE = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
CLASS_RE = re.compile(r"[a-z0-9 _-]{1,40}\Z")


def parse_hhmm(text):
    if not isinstance(text, str) or not TIME_RE.fullmatch(text):
        raise ValueError("Times must be HH:MM (24-hour), e.g. 23:00")
    hours, minutes = text.split(":")
    return dtime(int(hours), int(minutes))


def in_schedule(start, end, moment):
    """True when wall-clock `moment` (datetime or time) is in [start, end). Crosses midnight when end < start."""
    now = moment.time() if isinstance(moment, datetime) else moment
    start, end = parse_hhmm(start), parse_hhmm(end)
    if start == end:
        return True  # e.g. 00:00-00:00 means all day
    if start < end:
        return start <= now < end
    return now >= start or now < end


def clean_settings(incoming, current=None):
    """Validate owner input and merge it over the current settings."""
    updated = {**DEFAULTS, **(current or {})}
    for key, default in DEFAULTS.items():
        if key not in incoming or key == "cameras":
            continue
        value = incoming[key]
        if isinstance(default, bool):
            value = bool(value)
        elif isinstance(default, int):
            value = int(value)
        elif isinstance(default, float):
            value = float(value)
        else:
            value = str(value).strip()[:200]
        updated[key] = value
    if not 1 <= updated["confirm_frames"] <= 30:
        raise ValueError("Confirmation frames must be 1-30")
    if not 0 <= updated["cooldown_seconds"] <= 86400:
        raise ValueError("Cooldown must be 0-86400 seconds")
    if not 0 <= updated["min_confidence"] <= 1:
        raise ValueError("Minimum confidence must be between 0 and 1")
    try:
        ZoneInfo(updated["timezone"])
    except Exception as exc:
        raise ValueError("Unknown time zone, e.g. Asia/Kolkata") from exc
    if "cameras" in incoming:
        if not isinstance(incoming["cameras"], dict) or len(incoming["cameras"]) > 64:
            raise ValueError("Invalid camera schedules")
        cameras = {}
        for name, schedule in incoming["cameras"].items():
            name = str(name).strip()[:80]
            if not name or not isinstance(schedule, dict):
                raise ValueError("Invalid camera schedule")
            start, end = str(schedule.get("start", "23:00")), str(schedule.get("end", "06:00"))
            parse_hhmm(start)
            parse_hhmm(end)
            classes = schedule.get("classes") or DEFAULT_CLASSES
            if isinstance(classes, str):
                classes = classes.split(",")
            classes = sorted({str(item).strip().lower() for item in classes if str(item).strip()})
            if not classes or len(classes) > 20 or not all(CLASS_RE.fullmatch(item) for item in classes):
                raise ValueError("Object classes must be simple names, e.g. person, car")
            cameras[name] = {"enabled": bool(schedule.get("enabled", True)), "start": start, "end": end,
                             "classes": classes}
        updated["cameras"] = cameras
    server = updated["ntfy_server"].rstrip("/") or DEFAULTS["ntfy_server"]
    if urlparse(server).scheme not in {"http", "https"}:
        raise ValueError("ntfy server must start with http:// or https://")
    updated["ntfy_server"] = server
    if updated["ntfy_topic"] and not TOPIC_RE.fullmatch(updated["ntfy_topic"]):
        raise ValueError("ntfy topic may use letters, digits, - and _ only (max 64)")
    if updated["ntfy_enabled"] and not updated["ntfy_topic"]:
        raise ValueError("Phone push needs an ntfy topic")
    return updated


def load_settings(root):
    from event_store import get_setting
    return {**DEFAULTS, **(get_setting(root, "intrusion", {}) or {})}


def save_settings(root, incoming):
    from event_store import set_setting
    updated = clean_settings(incoming, load_settings(root))
    set_setting(root, "intrusion", updated)
    return updated


class IntrusionDetector:
    """Decides when a scheduled camera sees an intrusion. No I/O; time comes from injected clocks.

    `clock()` gives monotonic seconds (cooldown); `now()` gives a datetime (schedule, owner's time zone).
    """

    def __init__(self, settings, clock=time.monotonic, now=None):
        self.settings = settings
        self.clock = clock
        self.now = now or (lambda: datetime.now(ZoneInfo(self.settings.get("timezone") or DEFAULT_TIMEZONE)))
        self.streaks = {}      # camera -> consecutive frames with a qualifying object
        self.last_alert = {}   # camera -> clock() of the last alert

    def schedule_for(self, camera):
        if not self.settings.get("enabled"):
            return None
        schedule = (self.settings.get("cameras") or {}).get(camera)
        return schedule if schedule and schedule.get("enabled", True) else None

    def active(self, camera):
        schedule = self.schedule_for(camera)
        if not schedule:
            return False
        moment = self.now()
        if moment.tzinfo is not None:
            moment = moment.astimezone(ZoneInfo(self.settings.get("timezone") or DEFAULT_TIMEZONE))
        return in_schedule(schedule["start"], schedule["end"], moment)

    def matches(self, camera, detections, in_zone=None):
        schedule = self.schedule_for(camera) or {}
        classes = set(schedule.get("classes") or DEFAULT_CLASSES)
        floor = float(self.settings.get("min_confidence", 0))
        return [item for item in detections
                if str(item.get("class_name", "")).lower() in classes
                and float(item.get("confidence") or 0) >= floor
                and (in_zone is None or in_zone(item))]

    def update(self, camera, detections, in_zone=None):
        """Feed one frame. Returns the qualifying detections when an alert should fire, else []."""
        if not self.active(camera):
            self.streaks.pop(camera, None)
            return []
        hits = self.matches(camera, detections, in_zone)
        if not hits:
            self.streaks[camera] = 0
            return []
        self.streaks[camera] = self.streaks.get(camera, 0) + 1
        if self.streaks[camera] < int(self.settings.get("confirm_frames", 1)):
            return []
        now = self.clock()
        last = self.last_alert.get(camera)
        if last is not None and now - last < float(self.settings.get("cooldown_seconds", 0)):
            return []
        self.last_alert[camera] = now
        self.streaks[camera] = 0
        return hits


def message_for(event):
    source = event.get("source") or {}
    camera = source.get("camera") or "camera"
    names = sorted({item.get("class_name", "object") for item in event.get("detections") or []}) or ["object"]
    return f"After-hours intrusion on {camera} at {event.get('timestamp')}: {', '.join(names)} seen."


def send_ntfy(settings, title, text, click=None, opener=None):
    """Push to the owner's phone through ntfy.sh (free; the phone subscribes to the topic in the ntfy app)."""
    url = f"{settings['ntfy_server'].rstrip('/')}/{quote(settings['ntfy_topic'])}"
    headers = {"Title": title[:200], "Priority": "high", "Tags": "rotating_light", "User-Agent": "helmet-alerts/1.0"}
    if click:
        headers["Click"] = click
    with (opener or urlopen)(Request(url, data=text[:3000].encode(), headers=headers, method="POST"), timeout=10) as response:
        if response.status >= 300:
            raise OSError(f"ntfy returned HTTP {response.status}")
    return "ntfy"


class IntrusionMonitor:
    """Glue for the detector loop: reload settings, run the detector, save the event, queue the alert."""

    RELOAD_SECONDS = 5

    def __init__(self, root, alerts=None, clock=time.monotonic, now=None, save=None):
        self.root = root
        self.alerts = alerts
        self.clock = clock
        self.detector = IntrusionDetector(load_settings(root), clock=clock, now=now)
        self.loaded_at = clock()
        self.save = save

    def _refresh(self):
        if self.clock() - self.loaded_at >= self.RELOAD_SECONDS:
            self.detector.settings = load_settings(self.root)
            self.loaded_at = self.clock()

    def watching(self, *names):
        """True when night watch is on for this camera (by id or name), so the people detector is needed."""
        self._refresh()
        return any(self.detector.schedule_for(name) for name in names)

    def process(self, camera, frame, detections, in_zone=None, source=None, aliases=()):
        self._refresh()
        # Schedules are saved by camera id; older settings used the camera name, so try each alias in turn.
        saved = self.detector.settings.get("cameras") or {}
        camera = next((key for key in (camera, *aliases) if key in saved), camera)
        hits = self.detector.update(camera, detections, in_zone)
        if not hits:
            return None
        from event_store import save_intrusion_event
        save = self.save or save_intrusion_event
        event = save(frame, hits, root=self.root, source=source or {"type": "camera", "camera": camera},
                     confirmation_frames=int(self.detector.settings.get("confirm_frames", 1)))
        if self.alerts is not None:
            self.alerts.notify(event, Path(self.root) / event["date"] / "intrusion" / event["id"] / "event.jpg")
        return event
