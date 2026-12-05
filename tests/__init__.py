"""Test suite. Model weights are never downloaded during tests."""
import os

os.environ.setdefault("HELMET_NO_DOWNLOAD", "1")
