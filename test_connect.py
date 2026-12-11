"""Tests for the pieces that join the CCTV features together: zones drawing, live counts, intrusion
schedules kept by camera id, the service copying cctv/ and trusting the owner's Tailscale name."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np

from cctv import intrusion, zones
import install_service
from test_intrusion import Clock
from test_server_features import Client

AREAS = {"zones": [{"name": "Gate", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]}],
         "lines": [{"name": "Door", "points": [[0.2, 0.8], [0.8, 0.8]]}]}


class DrawingTests(unittest.TestCase):
    def test_arrow_points_to_in_side(self):
        line = ((0.2, 0.8), (0.8, 0.8))
        start, end = zones.in_arrow(line)
        self.assertGreater(zones.side_of_line(end, line), 0, "arrow must point to the side counted as 'in'")
        self.assertAlmostEqual(start[0], 0.5)

    def test_draw_areas_marks_the_frame(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        tracker = zones.ZoneTracker()
        tracker.set_areas("c1", AREAS)
        zones.draw_areas(frame, zones.validate_areas(AREAS), tracker.get_counts("c1"))
        self.assertGreater(int(frame.sum()), 0)


class IntrusionByIdTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def monitor(self, key):
        intrusion.save_settings(self.root, {"enabled": True, "confirm_frames": 1, "cooldown_seconds": 0,
                                            "cameras": {key: {"start": "23:00", "end": "06:00"}}})
        clock = Clock()
        saved = []
        monitor = intrusion.IntrusionMonitor(self.root, None, clock=clock, now=lambda: clock.wall,
                                             save=lambda frame, hits, **kw: saved.append(kw["source"]) or {"id": "x"})
        return monitor, saved

    def test_schedule_by_id_survives_rename(self):
        monitor, saved = self.monitor("cam123")
        self.assertTrue(monitor.watching("cam123", "Renamed gate"))
        person = {"class_name": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10], "track_id": 1}
        self.assertIsNotNone(monitor.process("cam123", None, [person], aliases=("Renamed gate",)))

    def test_old_schedule_by_name_still_works(self):
        monitor, _ = self.monitor("Gate")
        self.assertTrue(monitor.watching("cam123", "Gate"))
        person = {"class_name": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10], "track_id": 1}
        self.assertIsNotNone(monitor.process("cam123", None, [person], aliases=("Gate",)))
        self.assertFalse(monitor.watching("other", "Other"))


class ServiceTests(unittest.TestCase):
    def test_tailscale_name_is_trusted(self):
        env = install_service.service_config(Path("/r"), ["192.168.1.8:8003"],
                                             private_hosts=["mac.tail1234.ts.net"])["EnvironmentVariables"]
        self.assertEqual(env["HELMET_ALLOWED_HOSTS"], "192.168.1.8:8003,mac.tail1234.ts.net")
        self.assertEqual(env["HELMET_AUTH"], "1")
        self.assertNotIn("HELMET_ALLOWED_HOSTS", install_service.service_config(Path("/r"))["EnvironmentVariables"])

    def test_tailscale_detection(self):
        ok = MagicMock(returncode=0, stdout=json.dumps({"Self": {"DNSName": "Mac.tail1234.ts.net."}}))
        self.assertEqual(install_service.tailscale_hosts(run=lambda *a, **k: ok), ["mac.tail1234.ts.net"])

        def missing(*args, **kwargs):
            raise FileNotFoundError

        self.assertEqual(install_service.tailscale_hosts(run=missing), [])
        self.assertEqual(install_service.tailscale_hosts(
            run=lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("t", 5))), [])

    def test_runtime_copy_includes_cctv(self):
        source = Path(install_service.__file__).read_text()
        self.assertIn('project / "cctv"', source)


class CountsApiTests(unittest.TestCase):
    def setUp(self):
        from dashboard import DashboardServer
        self.temp = tempfile.TemporaryDirectory()
        self.server = DashboardServer(port=0, storage=Path(self.temp.name), require_auth=True).start()
        self.base = f"http://127.0.0.1:{self.server.port}"

    def tearDown(self):
        self.server.close()
        self.temp.cleanup()

    def test_counts_need_login_and_report_tracker(self):
        self.assertEqual(Client(self.base).status_of("/api/cameras/c1/counts"), 401)
        admin = Client(self.base)
        admin.call("/api/setup", {"username": "admin", "password": "correct horse battery"})
        self.assertEqual(admin.call("/api/cameras/c1/counts")["counts"], {"zones": {}, "lines": {}})
        self.server.zones = zones.ZoneTracker()
        self.server.zones.set_areas("c1", AREAS)
        self.server.zones.update("c1", [{"class_name": "person", "confidence": 0.9, "bbox": [0.2, 0.2, 0.3, 0.3],
                                         "track_id": 7}], 1.0)
        self.assertEqual(admin.call("/api/cameras/c1/counts")["counts"]["zones"]["Gate"]["enter"], 1)


if __name__ == "__main__":
    unittest.main()
