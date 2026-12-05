"""Hugging Face Space: upload a photo or a short video of two-wheeler riders and get helmet / no-helmet boxes.

Runs the same YOLOv8 model and calibrated thresholds as the Helmet app (helmet/demo.py). Nothing is stored.
Local run:  pip install -r space/requirements.txt "gradio>=5,<6" && python space/app.py
"""
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
# In the repo the package sits one level up; in the built Space folder it sits beside this file.
sys.path.insert(0, str(HERE if (HERE / "helmet").is_dir() else HERE.parent))

import gradio as gr  # noqa: E402

from helmet.demo import MAX_VIDEO_SECONDS, annotate_image, annotate_video, load_model  # noqa: E402

SAMPLES = HERE / "samples" if (HERE / "samples").is_dir() else HERE.parent / "samples"
MODEL = load_model()


def run_image(image):
    if image is None:
        raise gr.Error("Upload a photo first.")
    annotated, counts, _ = annotate_image(MODEL, image)
    return annotated, counts


def run_video(video):
    if not video:
        raise gr.Error("Upload a video first.")
    output = Path(tempfile.mkdtemp()) / "annotated.mp4"
    path, summary = annotate_video(MODEL, video, output)
    return str(path), summary


with gr.Blocks(title="Helmet detection demo") as demo:
    gr.Markdown(
        "# Helmet detection for two-wheeler riders\n"
        "YOLOv8n trained on 5,273 images; boxes use the thresholds tuned on validation data "
        "(helmet 0.50, no-helmet 0.37). Riders and bikes are the weak classes (test recall about 0.4), "
        "so missing rider/bike boxes are expected. Source: "
        "[github.com/NamanVasani/HELMET_DETECTION](https://github.com/NamanVasani/HELMET_DETECTION)."
    )
    with gr.Tab("Photo"):
        with gr.Row():
            photo_in = gr.Image(type="numpy", label="Photo")
            photo_out = gr.Image(type="numpy", label="Detections")
        photo_counts = gr.JSON(label="Boxes per class")
        gr.Button("Detect", variant="primary").click(run_image, photo_in, [photo_out, photo_counts])
        examples = sorted(str(path) for path in SAMPLES.glob("*.jpg"))
        if examples:
            gr.Examples(examples, photo_in, label="Sample photos (CC BY 4.0, see samples/ATTRIBUTION.md)")
    with gr.Tab("Video"):
        gr.Markdown(f"Short clips only: the first {MAX_VIDEO_SECONDS} seconds are processed on a free CPU.")
        with gr.Row():
            video_in = gr.Video(label="Video")
            video_out = gr.Video(label="Tracked detections", format="mp4")
        video_summary = gr.JSON(label="Summary")
        gr.Button("Detect and track", variant="primary").click(run_video, video_in, [video_out, video_summary])

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
