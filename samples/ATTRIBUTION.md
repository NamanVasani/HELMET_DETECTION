# Sample images

Six test-split images used by the demo video, the Hugging Face Space and the README GIF. They are **not** used for
training or for the reported metrics' tuning (they come from the held-out test folders).

| File | Source dataset | Licence |
|---|---|---|
| `street-group.jpg` | [Helmet Detection – Balanced dataset](https://universe.roboflow.com/helmet-detection-cknan/helmet-detection-v0zk7) (helmet-detection-cknan, Roboflow Universe), test image `1-62-` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `riders-1.jpg` … `riders-5.jpg` | [With and Without Helmet](https://universe.roboflow.com/learning-evidence/helmet-detection_yolov8) (learning-evidence, Roboflow Universe), test images `BikesHelmets354`, `train467`, `train460`, `train172`, `train368` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

`sample-clip.mp4` (not committed; about 4 MB) is generated from these stills by `scripts/make_sample_clip.py` (slow pans and zooms, so the
tracker and auto-zoom have something to follow). It is a slideshow of still photos, not road footage.
