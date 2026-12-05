"""Download the trained weights on first run instead of committing them to git.

model-manifest.json names the file, its SHA-256 and a download URL (a GitHub Release asset). The file is
downloaded to a temporary name, checked against the SHA-256 and only then moved into place, so a broken
or tampered download is never loaded. Set HELMET_MODEL_URL to use a mirror (for example a Hugging Face
Hub file URL). HELMET_NO_DOWNLOAD=1 turns downloading off (the test suite uses it).
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

from helmet.paths import MODEL_MANIFEST, ROOT

CHUNK = 1 << 20


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path=MODEL_MANIFEST):
    return json.loads(Path(path).read_text())


def ensure_model(target=None, manifest_path=MODEL_MANIFEST, url=None, quiet=False):
    """Return the path to verified weights, downloading them once if they are missing.

    An existing file is trusted as is (it may be a newer local checkpoint); thresholds.json still refuses to load
    calibration for a checkpoint whose SHA-256 differs, so a mismatch cannot silently use wrong thresholds.
    """
    manifest = read_manifest(manifest_path)
    target = Path(target) if target else ROOT / manifest["file"]
    if target.is_file() or os.environ.get("HELMET_NO_DOWNLOAD") == "1":
        return target
    url = url or os.environ.get("HELMET_MODEL_URL") or manifest.get("url")
    if not url:
        raise FileNotFoundError(f"{target} is missing and model-manifest.json has no download url")
    if not quiet:
        print(f"Downloading model weights from {url} …")
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".download-", suffix=".pt", dir=target.parent)
    try:
        digest = hashlib.sha256()
        with os.fdopen(handle, "wb") as output, urlopen(Request(url, headers={"User-Agent": "helmet-model-fetch"}),
                                                        timeout=60) as response:
            for block in iter(lambda: response.read(CHUNK), b""):
                digest.update(block)
                output.write(block)
        if digest.hexdigest() != manifest["sha256"]:
            raise ValueError(f"Downloaded weights do not match model-manifest.json "
                             f"(got {digest.hexdigest()[:12]}…, expected {manifest['sha256'][:12]}…)")
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    if not quiet:
        print(f"Model ready: {target} (sha256 {manifest['sha256'][:12]}…)")
    return target
