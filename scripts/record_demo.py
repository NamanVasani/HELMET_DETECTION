"""Record the README / landing-page demo with Playwright: the real app on the bundled sample clip.

    pip install playwright && playwright install chromium        # once, in any Python
    python scripts/make_sample_clip.py                            # builds samples/sample-clip.mp4
    .venv/bin/python scripts/demo_server.py                       # prints "DEMO READY http://127.0.0.1:PORT"
    python scripts/record_demo.py --url http://127.0.0.1:PORT     # writes the raw recording
    python scripts/make_demo_gif.py ...                           # README GIF (see that script)

Every box in the video comes from the model running live in that server; nothing is mocked.
"""
import argparse
from pathlib import Path
import shutil
import tempfile
import time

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SIZE = {"width": 1280, "height": 720}


def pause(page, seconds):
    page.wait_for_timeout(int(seconds * 1000))


def wait_for_video(page, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = page.evaluate("fetch('/api/status').then(r => r.json()).then(s => s.video.state)")
        if state in ("complete", "failed"):
            return state
        pause(page, 0.5)
    raise TimeoutError("video analysis did not finish")


def record(url, clip, output):
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(viewport=SIZE, record_video_dir=temp, record_video_size=SIZE,
                                      color_scheme="light", reduced_motion="no-preference")
        page = context.new_page()
        page.goto(url)
        page.wait_for_selector("#app:not([hidden])")
        pause(page, 2.5)                                   # empty Review screen (loop point)
        page.click('[data-tab="live"]')
        pause(page, 1.5)
        page.set_input_files("#video-file", str(clip))
        pause(page, 1)
        page.click("#analyze-video")
        assert wait_for_video(page) == "complete"        # live stream shows tracking and auto-zoom meanwhile
        pause(page, 1)
        page.click('[data-tab="review"]')
        page.wait_for_selector("#events article.card")
        pause(page, 3)
        page.locator("#events article.card img").first.click()
        pause(page, 2.5)
        page.keyboard.press("Escape")
        pause(page, 1)
        page.click("#quick-toggle")
        pause(page, 2)
        for key in ("c", "c", "f"):
            page.keyboard.press(key)
            pause(page, 1.6)
        page.click("#quick-toggle")
        pause(page, 1)
        page.click('[data-tab="analytics"]')
        pause(page, 3.5)
        page.click('[data-tab="review"]')
        pause(page, 2.5)
        video = page.video
        context.close()
        browser.close()
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(video.path(), output)
    print(f"Saved {output} ({output.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="the DEMO READY address printed by scripts/demo_server.py")
    parser.add_argument("--clip", type=Path, default=ROOT / "samples/sample-clip.mp4")
    parser.add_argument("--output", type=Path, default=ROOT / "site/media/demo-raw.webm")
    args = parser.parse_args()
    record(args.url, args.clip, args.output)


if __name__ == "__main__":
    main()
