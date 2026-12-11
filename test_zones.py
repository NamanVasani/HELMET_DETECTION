"""Zones and counting lines: geometry, tracker events/counts, config validation and the owner-only API."""
from pathlib import Path
import tempfile
import unittest

from cctv.zones import ZoneTracker, bottom_centre, point_in_polygon, segments_intersect, side_of_line, validate_areas
from test_server_features import Client

SQUARE = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]
AREAS = {"zones": [{"name": "Lane", "points": SQUARE}], "lines": [{"name": "Gate", "points": [[0.8, 0.0], [0.8, 1.0]]}]}


def det(track_id, x, y, name="motorcycle"):
    """Box whose bottom-centre is (x, y)."""
    return {"class_name": name, "confidence": 0.9, "bbox": [x - 0.05, y - 0.1, x + 0.05, y], "track_id": track_id}


class GeometryTests(unittest.TestCase):
    def test_point_in_polygon(self):
        self.assertTrue(point_in_polygon((0.4, 0.4), SQUARE))
        self.assertFalse(point_in_polygon((0.1, 0.4), SQUARE))
        self.assertFalse(point_in_polygon((0.4, 0.7), SQUARE))
        concave = [[0, 0], [1, 0], [1, 1], [0.5, 0.4], [0, 1]]
        self.assertFalse(point_in_polygon((0.5, 0.8), concave))
        self.assertTrue(point_in_polygon((0.2, 0.5), concave))

    def test_bottom_centre_and_sides(self):
        self.assertEqual(bottom_centre([10, 20, 30, 60]), (20.0, 60.0))
        line = ((0, 0), (0, 1))
        self.assertGreater(side_of_line((-1, 0.5), line) * side_of_line((-2, 0.1), line), 0)
        self.assertLess(side_of_line((-1, 0.5), line) * side_of_line((1, 0.5), line), 0)
        self.assertEqual(side_of_line((0, 3), line), 0)

    def test_segments_intersect(self):
        self.assertTrue(segments_intersect((0, 0), (1, 1), (0, 1), (1, 0)))
        self.assertFalse(segments_intersect((0, 0), (1, 0), (0, 1), (1, 1)))
        self.assertFalse(segments_intersect((0, 0), (0.4, 0.4), (0, 1), (1, 0)), "stops short of the line")
        self.assertTrue(segments_intersect((0, 0), (0.5, 0.5), (0, 1), (1, 0)), "touching counts")


class ValidationTests(unittest.TestCase):
    def test_valid_and_empty(self):
        self.assertEqual(validate_areas(None), {"zones": [], "lines": []})
        self.assertEqual(validate_areas(AREAS)["lines"][0]["points"], [[0.8, 0.0], [0.8, 1.0]])

    def test_rejects_bad_shapes(self):
        bad = [
            {"zones": [{"name": "A", "points": SQUARE[:2]}]},
            {"lines": [{"name": "L", "points": [[0, 0]]}]},
            {"lines": [{"name": "L", "points": [[0.5, 0.5], [0.5, 0.5]]}]},
            {"zones": [{"name": "A", "points": [[0, 0], [2, 0], [0, 1]]}]},
            {"zones": [{"name": "<b>", "points": SQUARE}]},
            {"zones": [{"name": "A", "points": SQUARE}], "lines": [{"name": "a", "points": [[0, 0], [1, 1]]}]},
            {"zones": [{"name": "A", "points": [["x", 0], [1, 0], [0, 1]]}]},
            {"zones": "nope"},
            ["not", "a", "dict"],
        ]
        for areas in bad:
            with self.subTest(areas=areas), self.assertRaises(ValueError):
                validate_areas(areas)


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = ZoneTracker(track_ttl=2)
        self.tracker.set_areas("c1", AREAS)

    def test_zone_enter_and_exit(self):
        self.assertEqual(self.tracker.update("c1", [det(1, 0.1, 0.4)], 0), [])
        events = self.tracker.update("c1", [det(1, 0.4, 0.4)], 1)
        self.assertEqual(events, [{"type": "zone_enter", "zone": "Lane", "track_id": 1, "class_name": "motorcycle",
                                   "direction": "in", "ts": 1}])
        self.assertEqual(self.tracker.update("c1", [det(1, 0.45, 0.4)], 2), [], "no repeat while inside")
        self.assertEqual(self.tracker.get_counts("c1")["zones"]["Lane"], {"enter": 1, "exit": 0, "inside": 1})
        events = self.tracker.update("c1", [det(1, 0.7, 0.4)], 3)
        self.assertEqual([(e["type"], e["direction"]) for e in events], [("zone_exit", "out")])
        self.assertEqual(self.tracker.get_counts("c1")["zones"]["Lane"], {"enter": 1, "exit": 1, "inside": 0})

    def test_first_sighting_inside_counts_as_enter(self):
        events = self.tracker.update("c1", [det(5, 0.4, 0.4)], 0)
        self.assertEqual(events[0]["type"], "zone_enter")

    def test_line_cross_both_directions(self):
        self.tracker.update("c1", [det(1, 0.7, 0.5), det(2, 0.9, 0.5)], 0)
        events = self.tracker.update("c1", [det(1, 0.9, 0.5), det(2, 0.7, 0.5)], 1)
        crossing = {e["track_id"]: e["direction"] for e in events if e["type"] == "line_cross"}
        self.assertEqual(set(crossing.values()), {"in", "out"})
        self.assertNotEqual(crossing[1], crossing[2])
        self.assertEqual(self.tracker.get_counts("c1")["lines"]["Gate"], {"in": 1, "out": 1})

    def test_line_jitter_and_landing_on_line(self):
        self.tracker.update("c1", [det(1, 0.79, 0.5)], 0)
        self.assertEqual(self.tracker.update("c1", [det(1, 0.8, 0.5)], 1), [], "exactly on the line: no event yet")
        events = self.tracker.update("c1", [det(1, 0.81, 0.5)], 2)
        self.assertEqual(len([e for e in events if e["type"] == "line_cross"]), 1)
        self.assertEqual(self.tracker.update("c1", [det(1, 0.8, 0.5)], 3), [])
        self.assertEqual(self.tracker.update("c1", [det(1, 0.81, 0.5)], 4), [], "back on its own side: no recount")

    def test_crossing_beyond_line_end_is_ignored(self):
        tracker = ZoneTracker()
        tracker.set_areas("c", {"lines": [{"name": "Short", "points": [[0.5, 0.0], [0.5, 0.3]]}]})
        tracker.update("c", [det(1, 0.4, 0.8)], 0)
        self.assertEqual(tracker.update("c", [det(1, 0.6, 0.8)], 1), [])

    def test_lost_track_exits_zone_and_pixels(self):
        self.tracker.update("c1", [det(1, 40, 40)], 0, frame_size=(100, 100))
        self.assertEqual(self.tracker.get_counts("c1")["zones"]["Lane"]["inside"], 1)
        self.assertEqual(self.tracker.update("c1", [], 1), [], "still within ttl")
        events = self.tracker.update("c1", [], 5)
        self.assertEqual([(e["type"], e["direction"]) for e in events], [("zone_exit", "lost")])
        self.assertEqual(self.tracker.get_counts("c1")["zones"]["Lane"]["inside"], 0)

    def test_untracked_and_unknown_camera(self):
        self.assertEqual(self.tracker.update("c1", [dict(det(None, 0.4, 0.4))], 0), [])
        self.assertEqual(self.tracker.update("other", [det(1, 0.4, 0.4)], 0), [])
        self.assertEqual(self.tracker.get_counts("other"), {"zones": {}, "lines": {}})

    def test_cameras_are_independent(self):
        self.tracker.set_areas("c2", AREAS)
        self.tracker.update("c1", [det(1, 0.4, 0.4)], 0)
        self.assertEqual(self.tracker.get_counts("c2")["zones"]["Lane"]["enter"], 0)


class AreasApiTests(unittest.TestCase):
    def setUp(self):
        from dashboard import DashboardServer
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.server = DashboardServer(port=0, storage=self.root, require_auth=True).start()
        self.base = f"http://127.0.0.1:{self.server.port}"

    def tearDown(self):
        self.server.close()
        self.temp.cleanup()

    def test_owner_only_and_round_trip(self):
        admin = Client(self.base)
        admin.call("/api/setup", {"username": "admin", "password": "correct horse battery"})
        camera = admin.call("/api/cameras", {"cameras": [{"name": "Gate 1", "url": "rtsp://10.0.0.5/s"}]},
                            method="PUT")["cameras"][0]
        path = f"/api/cameras/{camera['id']}/areas"
        self.assertEqual(admin.call(path)["areas"], {"zones": [], "lines": []})
        self.assertEqual(admin.call(path, {"areas": AREAS}, method="PUT")["areas"]["zones"][0]["name"], "Lane")
        self.assertEqual(admin.call(path)["areas"]["lines"][0]["name"], "Gate")
        self.assertEqual(admin.call("/api/cameras")["cameras"][0]["areas"]["zones"][0]["name"], "Lane")
        self.assertEqual(admin.status_of(path, {"areas": {"lines": [{"name": "x", "points": [[0, 0]]}]}}, "PUT"), 400)
        self.assertEqual(admin.status_of("/api/cameras/ffff/areas"), 404)
        # The camera list editor does not send areas: saving it keeps them.
        listed = admin.call("/api/cameras")["cameras"][0]
        listed.pop("areas")
        admin.call("/api/cameras", {"cameras": [dict(listed, name="Gate 1 north")]}, method="PUT")
        self.assertEqual(admin.call(path)["areas"]["lines"][0]["name"], "Gate")

        for role in ("reviewer", "viewer"):
            admin.call("/api/users", {"username": f"{role}1", "password": "long enough pass", "role": role})
            other = Client(self.base)
            other.call("/api/login", {"username": f"{role}1", "password": "long enough pass"})
            with self.subTest(role=role):
                self.assertEqual(other.status_of(path), 403)
                self.assertEqual(other.status_of(path, {"areas": {}}, "PUT"), 403)
        self.assertEqual(Client(self.base).status_of(path), 401)


if __name__ == "__main__":
    unittest.main()
