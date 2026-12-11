"""Phone app (PWA) tests: manifest, service worker, icons, and that login still guards every API."""
from http.cookiejar import CookieJar
import json
from pathlib import Path
import re
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import HTTPCookieProcessor, Request, build_opener

from dashboard import DashboardServer

STATIC = Path(__file__).resolve().parent / "static"


class PwaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.server = DashboardServer(port=0, storage=Path(self.temp.name), require_auth=True).start()
        self.base = f"http://127.0.0.1:{self.server.port}"
        self.opener = build_opener(HTTPCookieProcessor(CookieJar()))

    def tearDown(self):
        self.server.close()
        self.temp.cleanup()

    def get(self, path, headers=None):
        try:
            with self.opener.open(Request(self.base + path, headers=headers or {}), timeout=10) as response:
                return response.status, response.headers, response.read()
        except HTTPError as error:
            return error.code, error.headers, error.read()

    def post(self, path, payload, headers=None):
        request = Request(self.base + path, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with self.opener.open(request, timeout=10) as response:
                return response.status, response.headers
        except HTTPError as error:
            return error.code, error.headers

    def test_manifest_is_served_and_valid(self):
        status, headers, body = self.get("/manifest.webmanifest")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "application/manifest+json")
        manifest = json.loads(body)
        self.assertEqual(manifest["start_url"], "/")
        self.assertEqual(manifest["scope"], "/")
        self.assertEqual(manifest["display"], "standalone")
        sizes = {icon["sizes"] for icon in manifest["icons"]}
        self.assertTrue({"192x192", "512x512"} <= sizes)
        for icon in manifest["icons"]:
            status, headers, data = self.get(icon["src"])
            self.assertEqual(status, 200, icon["src"])
            self.assertEqual(headers["Content-Type"].split(";")[0], icon["type"])
            if icon["type"] == "image/png":
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
                width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
                self.assertEqual(f"{width}x{height}", icon["sizes"])

    def test_service_worker_served_from_root_and_caches_only_shell(self):
        status, headers, body = self.get("/sw.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", headers["Content-Type"])
        self.assertEqual(headers["Service-Worker-Allowed"], "/")
        self.assertEqual(headers["Cache-Control"], "no-cache")
        shell = json.loads(re.search(r"const SHELL = (\[.*?\]);", body.decode(), re.S).group(1).replace("'", '"'))
        for path in shell:
            self.assertFalse(path.startswith(("/api", "/media", "/stream")), path)
            self.assertEqual(self.get(path)[0], 200, path)

    def test_index_links_manifest_and_apple_icon(self):
        _, _, body = self.get("/")
        for snippet in (b'rel="manifest" href="/manifest.webmanifest"', b'rel="apple-touch-icon"',
                        b'name="theme-color"', b'apple-mobile-web-app-capable'):
            self.assertIn(snippet, body)

    def test_every_api_still_requires_login(self):
        public = {"/", "/sw.js", "/manifest.webmanifest", "/static/{name}", "/healthz", "/helmet-certificate.crt",
                  "/api/session", "/api/login", "/api/setup", "/api/logout"}
        checked = 0
        for route in self.server.app.routes:
            path = getattr(route, "path", "")
            if path in public or not getattr(route, "methods", None):
                continue
            url = re.sub(r"\{[^}]+\}", "x", path)
            method = sorted(route.methods)[0]
            request = Request(self.base + url, data=b"{}" if method != "GET" else None, method=method,
                              headers={"Content-Type": "application/json"})
            with self.assertRaises(HTTPError, msg=f"{method} {path}") as caught:
                self.opener.open(request, timeout=10).close()
            self.assertIn(caught.exception.code, (400, 401), f"{method} {path}")
            if method == "GET":
                self.assertEqual(caught.exception.code, 401, path)
            checked += 1
        self.assertGreater(checked, 20)

    def test_session_cookie_is_httponly_strict_and_secure_behind_local_https_proxy(self):
        status, headers = self.post("/api/setup", {"username": "admin", "password": "correct horse battery"},
                                    {"X-Forwarded-Proto": "https"})
        self.assertEqual(status, 200)
        cookie = headers["Set-Cookie"].lower()
        for part in ("httponly", "samesite=strict", "secure", "path=/"):
            self.assertIn(part, cookie)

    def test_plain_http_cookie_is_not_marked_secure(self):
        _, headers = self.post("/api/setup", {"username": "admin", "password": "correct horse battery"})
        cookie = headers["Set-Cookie"].lower()
        self.assertIn("httponly", cookie)
        self.assertNotIn("secure", cookie)


if __name__ == "__main__":
    unittest.main()
