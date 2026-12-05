"""Run the real detector + dashboard against a throw-away storage folder, for demos and screen recordings.

    python scripts/demo_server.py            # prints the URL; Ctrl+C stops and deletes the temporary data

It listens on a free port chosen by the OS (port 0) on 127.0.0.1 with login off, so it never clashes with the
installed Helmet service on 8003 and never touches its events. Upload samples/sample-clip.mp4 in the Live tab to
see real detections.
"""
import argparse
from pathlib import Path
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python scripts/demo_server.py`
from helmet.detection import run_detector  # noqa: E402
from helmet.web.server import DashboardServer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=0, help="0 = any free port (default)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="helmet_demo_") as temp:
        server = DashboardServer(host="127.0.0.1", port=args.port, storage=Path(temp) / "events",
                                 require_auth=False).start()
        threading.Thread(target=run_detector, args=(server,), daemon=True, name="detector").start()
        deadline = time.monotonic() + 60
        while not server.accept_video and time.monotonic() < deadline:
            time.sleep(0.1)
        print(f"DEMO READY {server.url}", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            server.close()


if __name__ == "__main__":
    main()
