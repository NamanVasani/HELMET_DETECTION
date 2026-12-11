"""After-hours intrusion alerts: schedule across midnight, confirmation frames, cooldown, ntfy (mocked)."""

from datetime import datetime, time as dtime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import numpy as np

import alerts
from cctv import intrusion
from event_store import get_event, query_events

IST = ZoneInfo("Asia/Kolkata")


def person(confidence=0.9, box=(10, 10, 50, 70)):
    return {"class_name": "person", "confidence": confidence, "bbox": list(box), "track_id": 1}


class Clock:
    def __init__(self):
        self.t = 1000.0
        self.wall = datetime(2026, 12, 11, 23, 30, tzinfo=IST)

    def __call__(self):
        return self.t


def detector(clock, **overrides):
    settings = intrusion.clean_settings({
        "enabled": True, "confirm_frames": 3, "cooldown_seconds": 300,
        "cameras": {"Gate": {"enabled": True, "start": "23:00", "end": "06:00", "classes": ["person"]}}, **overrides})
    return intrusion.IntrusionDetector(settings, clock=clock, now=lambda: clock.wall)


class ScheduleTest(unittest.TestCase):
    def test_crosses_midnight(self):
        for hhmm, inside in (("22:59", False), ("23:00", True), ("23:59", True), ("00:00", True),
                             ("03:15", True), ("05:59", True), ("06:00", False), ("12:00", False)):
            hours, minutes = map(int, hhmm.split(":"))
            self.assertEqual(intrusion.in_schedule("23:00", "06:00", dtime(hours, minutes)), inside, hhmm)

    def test_same_day_window_and_all_day(self):
        self.assertTrue(intrusion.in_schedule("09:00", "17:00", dtime(9, 0)))
        self.assertFalse(intrusion.in_schedule("09:00", "17:00", dtime(17, 0)))
        self.assertTrue(intrusion.in_schedule("00:00", "00:00", dtime(13, 0)))

    def test_uses_owner_time_zone(self):
        clock = Clock()
        clock.wall = datetime(2026, 12, 11, 18, 0, tzinfo=ZoneInfo("UTC"))  # 23:30 in Kolkata
        self.assertTrue(detector(clock).active("Gate"))
        clock.wall = datetime(2026, 12, 11, 6, 0, tzinfo=ZoneInfo("UTC"))   # 11:30 in Kolkata
        self.assertFalse(detector(clock).active("Gate"))

    def test_validation(self):
        with self.assertRaises(ValueError):
            intrusion.clean_settings({"cameras": {"Gate": {"start": "25:00", "end": "06:00"}}})
        with self.assertRaises(ValueError):
            intrusion.clean_settings({"ntfy_enabled": True, "ntfy_topic": ""})
        with self.assertRaises(ValueError):
            intrusion.clean_settings({"ntfy_topic": "bad topic/with slash"})
        with self.assertRaises(ValueError):
            intrusion.clean_settings({"timezone": "Mars/Base"})
        saved = intrusion.clean_settings({"cameras": {"Gate": {"start": "23:00", "end": "06:00", "classes": "Person, car"}}})
        self.assertEqual(saved["cameras"]["Gate"]["classes"], ["car", "person"])
        self.assertFalse(intrusion.DEFAULTS["ntfy_enabled"])
        self.assertEqual(intrusion.clean_settings({"cameras": {"G": {}}})["cameras"]["G"]["classes"], ["person"])


class DetectorTest(unittest.TestCase):
    def test_needs_confirmation_frames(self):
        clock = Clock()
        found = detector(clock)
        self.assertEqual(found.update("Gate", [person()]), [])
        self.assertEqual(found.update("Gate", [person()]), [])
        self.assertEqual(len(found.update("Gate", [person()])), 1)

    def test_gap_resets_streak(self):
        clock = Clock()
        found = detector(clock)
        found.update("Gate", [person()])
        found.update("Gate", [person()])
        found.update("Gate", [])
        self.assertEqual(found.update("Gate", [person()]), [])

    def test_cooldown_per_camera(self):
        clock = Clock()
        found = detector(clock, cameras={"Gate": {"start": "23:00", "end": "06:00"},
                                         "Yard": {"start": "23:00", "end": "06:00"}}, confirm_frames=1)
        self.assertTrue(found.update("Gate", [person()]))
        clock.t += 100
        self.assertEqual(found.update("Gate", [person()]), [])  # still cooling down
        self.assertTrue(found.update("Yard", [person()]))         # other camera is independent
        clock.t += 201
        self.assertTrue(found.update("Gate", [person()]))

    def test_filters(self):
        clock = Clock()
        found = detector(clock, confirm_frames=1)
        car = {"class_name": "car", "confidence": 0.9, "bbox": [0, 0, 5, 5], "track_id": None}
        self.assertEqual(found.update("Gate", [car, person(confidence=0.2)]), [])
        self.assertEqual(found.update("Gate", [person()], in_zone=lambda item: False), [])
        self.assertEqual(found.update("Unknown camera", [person()]), [])
        clock.wall = datetime(2026, 12, 11, 12, 0, tzinfo=IST)
        self.assertEqual(found.update("Gate", [person()]), [])
        clock.wall = datetime(2026, 12, 12, 2, 0, tzinfo=IST)
        self.assertTrue(found.update("Gate", [person()], in_zone=lambda item: item["bbox"][0] < 100))

    def test_disabled(self):
        clock = Clock()
        found = detector(clock, enabled=False, confirm_frames=1)
        self.assertEqual(found.update("Gate", [person()]), [])


class DeliveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_send_ntfy_request(self):
        response = MagicMock(status=200)
        opener = MagicMock()
        opener.return_value.__enter__.return_value = response
        settings = {"ntfy_server": "https://ntfy.sh", "ntfy_topic": "my-shop_42"}
        self.assertEqual(intrusion.send_ntfy(settings, "Title", "Body text", opener=opener), "ntfy")
        request = opener.call_args.args[0]
        self.assertEqual(request.full_url, "https://ntfy.sh/my-shop_42")
        self.assertEqual(request.data, b"Body text")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Title"), "Title")

    def test_monitor_saves_event_and_pushes(self):
        intrusion.save_settings(self.root, {
            "enabled": True, "confirm_frames": 2, "cooldown_seconds": 300, "ntfy_enabled": True, "ntfy_topic": "shop",
            "cameras": {"Gate": {"start": "23:00", "end": "06:00", "classes": ["person"]}}})
        clock = Clock()
        dispatcher = alerts.AlertDispatcher.__new__(alerts.AlertDispatcher)  # no background thread
        dispatcher.root, dispatcher.sent, dispatcher.clock, dispatcher.last_sent = self.root, 0, clock, None
        queued = []
        dispatcher.notify = lambda event, path=None: queued.append((event, path))
        monitor = intrusion.IntrusionMonitor(self.root, dispatcher, clock=clock, now=lambda: clock.wall)
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        self.assertIsNone(monitor.process("Gate", frame, [person()], source={"type": "rtsp", "camera": "Gate"}))
        event = monitor.process("Gate", frame, [person()], source={"type": "rtsp", "camera": "Gate"})
        self.assertEqual(event["category"], "intrusion")
        self.assertEqual(get_event(event["date"], event["id"], root=self.root)["category"], "intrusion")
        self.assertEqual(query_events(root=self.root, category="intrusion")[1], 1)
        folder = self.root / event["date"] / "intrusion" / event["id"]
        self.assertTrue((folder / "event.jpg").is_file() and (folder / "person.jpg").is_file())
        self.assertEqual(json.loads((folder / "event.json").read_text())["source"]["camera"], "Gate")
        self.assertEqual(len(queued), 1)
        # Cooldown: still in view, no second event.
        monitor.process("Gate", frame, [person()])
        self.assertIsNone(monitor.process("Gate", frame, [person()]))
        with patch("cctv.intrusion.urlopen") as opened:
            opened.return_value.__enter__.return_value = MagicMock(status=200)
            result = dispatcher.deliver(queued[0][0], queued[0][1])
        self.assertEqual(result, "sent:ntfy")  # normal alerts are off, so only the phone push goes out
        self.assertIn("/shop", opened.call_args.args[0].full_url)
        self.assertIn(b"After-hours intrusion on Gate", opened.call_args.args[0].data)

    def test_intrusion_skips_helmet_category_filter(self):
        alerts.save_settings(self.root, {"enabled": True, "webhook_url": "http://127.0.0.1:9/hook",
                                         "categories": ["no_helmet"]})
        dispatcher = alerts.AlertDispatcher.__new__(alerts.AlertDispatcher)
        dispatcher.root, dispatcher.sent = self.root, 0
        event = {"id": "event_1", "date": "2026-12-11", "timestamp": "2026-12-11T23:30:00+05:30",
                 "category": "intrusion", "source": {"camera": "Gate"}, "detections": [person()]}
        with patch("alerts.send_webhook") as webhook, patch("cctv.intrusion.urlopen") as opened:
            self.assertEqual(dispatcher.deliver(event), "sent:webhook")
        webhook.assert_called_once()
        opened.assert_not_called()  # ntfy is off by default


if __name__ == "__main__":
    unittest.main()
