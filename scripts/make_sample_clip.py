"""Build samples/sample-clip.mp4: a short 960x540 clip of slow pans/zooms over the bundled sample stills.

    python scripts/make_sample_clip.py

Used to demo video upload, tracking and auto-zoom without shipping road footage of real people. Each still starts
small in the frame (a "distant" rider) and grows, so the detector's auto-zoom has something to do.
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STILLS = ["street-group.jpg", "riders-1.jpg", "riders-3.jpg", "riders-4.jpg", "riders-5.jpg"]
WIDTH, HEIGHT, FPS, SECONDS_EACH = 960, 540, 10, 4


def frames_for(image):
    """Ease from 45% to 100% of the frame height, centred on a road-coloured backdrop."""
    total = FPS * SECONDS_EACH
    backdrop = np.full((HEIGHT, WIDTH, 3), (64, 64, 64), dtype=np.uint8)
    for index in range(total):
        t = index / (total - 1)
        ease = t * t * (3 - 2 * t)
        scale = (0.45 + 0.55 * ease) * HEIGHT / image.shape[0]
        width, height = int(image.shape[1] * scale), int(image.shape[0] * scale)
        width, height = min(width, WIDTH), min(height, HEIGHT)
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        frame = backdrop.copy()
        left, top = (WIDTH - width) // 2, (HEIGHT - height) // 2
        frame[top:top + height, left:left + width] = resized
        yield frame


def main():
    output = ROOT / "samples/sample-clip.mp4"
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    for name in STILLS:
        for frame in frames_for(cv2.imread(str(ROOT / "samples" / name))):
            writer.write(frame)
    writer.release()
    print(f"Wrote {output} ({output.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
