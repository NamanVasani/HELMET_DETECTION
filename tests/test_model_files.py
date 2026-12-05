import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from helmet.model_files import ensure_model


class ModelFetchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "release.pt"
        self.source.write_bytes(b"fake weights")
        self.manifest = self.root / "model-manifest.json"
        self.manifest.write_text(json.dumps({"file": "best.pt", "sha256": hashlib.sha256(b"fake weights").hexdigest(),
                                             "url": self.source.as_uri()}))
        self.env = patch.dict(os.environ, {"HELMET_NO_DOWNLOAD": "0"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def test_downloads_once_and_verifies_checksum(self):
        target = self.root / "models" / "best.pt"
        self.assertEqual(ensure_model(target, self.manifest, quiet=True), target)
        self.assertEqual(target.read_bytes(), b"fake weights")
        self.source.write_bytes(b"changed")  # an existing file is not downloaded again
        ensure_model(target, self.manifest, quiet=True)
        self.assertEqual(target.read_bytes(), b"fake weights")

    def test_rejects_a_tampered_download_and_leaves_nothing_behind(self):
        self.source.write_bytes(b"tampered")
        target = self.root / "best.pt"
        with self.assertRaises(ValueError):
            ensure_model(target, self.manifest, quiet=True)
        self.assertFalse(target.exists())
        self.assertEqual([p.name for p in self.root.glob(".download-*")], [])


if __name__ == "__main__":
    unittest.main()
