"""Cut the README GIF out of the recorded demo: the live-detection panel, about 12 s, looping without a jump.

    python scripts/make_demo_gif.py site/media/helmet-demo-2026-12.webm docs/images/demo.gif

The last frames cross-fade into the first one, so the loop point is invisible. To shrink the raw Playwright
recording first (VP9, about 1 MB a minute), Playwright's bundled ffmpeg works:
    ffmpeg -ss 0.2 -i raw.webm -c:v libvpx-vp9 -b:v 0 -crf 42 -row-mt 1 -an site/media/helmet-demo-2026-12.webm
"""
import argparse
from pathlib import Path

import cv2
from PIL import Image

CROP = (268, 99, 1248, 440)  # x1, y1, x2, y2 of the Live cards in a 1280x720 recording
WIDTH, START, STOP, STEP, FADE = 720, 95, 395, 2, 8


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("gif", type=Path)
    args = parser.parse_args()
    capture, frames = cv2.VideoCapture(str(args.video)), []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    x1, y1, x2, y2 = CROP
    height = int(WIDTH * (y2 - y1) / (x2 - x1))
    clip = [cv2.resize(frame[y1:y2, x1:x2], (WIDTH, height), interpolation=cv2.INTER_AREA)
            for frame in frames[START:STOP:STEP]]
    for index in range(FADE):
        weight = (index + 1) / (FADE + 1)
        clip[-FADE + index] = cv2.addWeighted(clip[-FADE + index], 1 - weight, clip[0], weight, 0)
    images = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in clip]
    palette = images[len(images) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    quantized = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    quantized[0].save(args.gif, save_all=True, append_images=quantized[1:], duration=80,  # ms: 25 fps recording, every 2nd frame
                      loop=0, optimize=True, disposal=1)
    print(f"Saved {args.gif} ({len(quantized)} frames, {args.gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
