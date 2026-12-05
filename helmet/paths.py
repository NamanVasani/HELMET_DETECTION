"""Project paths shared by every module (the repository root holds weights, thresholds and storage)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS_FILE = ROOT / "thresholds.json"
MODEL_MANIFEST = ROOT / "model-manifest.json"
