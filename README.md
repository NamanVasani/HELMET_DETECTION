# Helmet: helmet-compliance detection for two-wheeler riders, with human review

[![CI](https://github.com/NamanVasani/HELMET_DETECTION/actions/workflows/ci.yml/badge.svg)](https://github.com/NamanVasani/HELMET_DETECTION/actions/workflows/ci.yml)
· **[Product page](https://namanvasani.github.io/HELMET_DETECTION/)** · [53-second demo video](site/media/helmet-demo-2026-12.webm)
· [User guide](docs/USER_GUIDE.md)

## The problem

In India, riders without helmets are a big share of road deaths. Cameras are everywhere, but checking footage by
hand is slow, and a fully automatic system that fines people on a model's guess is unfair: models make mistakes.

Helmet finds riders without helmets in webcam, phone, CCTV or uploaded video, links each one to their bike and number
plate when it can, and **puts every case in front of a person** before it counts. Everything runs on one machine;
no footage leaves it.

![Live detection: the real model tracking riders and auto-zooming on distant ones](docs/images/demo.gif)

*Real output of the app on the bundled sample clip (CC BY 4.0 test photos, panned and zoomed). Green = helmet,
red = no helmet, blue = face locator used for zoom. Full walkthrough: [demo video](site/media/helmet-demo-2026-12.webm).*

## How it works

```mermaid
flowchart LR
    A[Webcam / phone / RTSP CCTV / uploaded video] --> B[YOLOv8n<br/>5 classes]
    B --> C[ByteTrack<br/>track IDs]
    C --> D{Distant rider?}
    D -- yes --> E[Auto-zoom crop<br/>second YOLO pass]
    D -- no --> F
    E --> F[Calibrated thresholds<br/>thresholds.json]
    F --> G[3-frame confirmation<br/>+ cooldown per track]
    G --> H[Link rider, bike, plate<br/>Tesseract plate OCR]
    H --> I[(SQLite + evidence<br/>faces blurred)]
    I --> J[FastAPI dashboard<br/>human review]
    J -- confirmed / false positive --> K[Guarded retraining<br/>never auto-swaps the model]
```

1. **Detect.** A YOLOv8n model I trained on 5,273 merged images finds helmet, no-helmet, number plate, rider and
   bike.
2. **Track and zoom.** ByteTrack follows each rider. Small, distant riders get a zoomed second look, which raised
   no-helmet recall on small crops from 0.28 to 0.70.
3. **Decide carefully.** A head only counts if it passes the threshold tuned on validation data (helmet **0.50**,
   no-helmet **0.37**, stored in `thresholds.json` and tied to the model's SHA-256) in 3 frames in a row.
4. **Review.** Evidence (with faces of compliant riders blurred) goes to a dashboard with keyboard quick review,
   analytics, exports and an audit log. Reviews can be exported as training data for the next model.

## Results

Test split from the source datasets after removing **553 val/test images that leaked from training**
(identical bytes, shared source names, and perceptual-hash near-duplicates found by `scripts/evaluate_model.py`).
Thresholds were chosen on validation only, then frozen. Model: YOLOv8n `helmet_v3`, 800 px inference.

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| helmet | 0.84 | 0.75 | 0.82 | 0.47 |
| no-helmet | 0.68 | 0.82 | 0.84 | 0.51 |
| number plate | 0.73 | 0.74 | 0.77 | 0.46 |
| rider | 0.77 | **0.37** | 0.58 | 0.31 |
| bike | 0.78 | **0.42** | 0.62 | 0.40 |
| **all (236 images)** | 0.76 | 0.62 | **0.73** | 0.43 |

At the frozen thresholds the app uses: helmet precision **0.94** / recall 0.60, no-helmet precision **0.79** /
recall 0.75.

| Comparison (same model unless noted) | Test images | mAP50 | Rider recall | Bike recall |
|---|---:|---:|---:|---:|
| Shipped v3, strict leakage filter (above) | 236 | **0.727** | 0.37 | 0.42 |
| Shipped v3, old filter (bytes + filenames only) | 280 | 0.745 | 0.42 | 0.46 |
| v4 candidate: v3 + pseudo-labelled riders/bikes, 12 epochs (**rejected**) | 280 | 0.684 | 0.64 | 0.67 |

There is no off-the-shelf baseline with helmet / no-helmet classes, so the honest comparisons are the stricter vs
older evaluation of the same model, and the fine-tune I tried and rejected because helmet, no-helmet and plate got
worse. Reports: [`reports/eval-v3-strict-2026-12-06/`](reports/eval-v3-strict-2026-12-06/evaluation.json),
[`reports/evaluation.json`](reports/evaluation.json), [`reports/eval-v4-2026-11-19/`](reports/eval-v4-2026-11-19/evaluation.json).

## Limitations

- **Riders and bikes are weak: recall 0.37 and 0.42** (0.42 / 0.46 on the older, looser split). Only one of the
  three merged datasets (555 of 5,273 training images) labels riders and bikes, so the model learned unlabelled
  riders as background. Result: many events have no linked bike or plate.
- **No-helmet precision is 0.79**, so about 1 in 5 flagged heads at the operating threshold is wrong. That is why
  nothing counts until a person confirms it.
- The removal of 107 near-duplicates dropped test mAP50 from 0.745 to 0.727, so the old number was slightly
  inflated by leakage. The check catches copies and light edits, not different frames of the same scene, so some
  optimism may remain.
- All numbers are on public dataset photos, **not independent road footage**. Night, rain, glare, motion blur and
  camera angle need checking on your own labelled clips.
- Plate OCR (Tesseract) is often wrong on small, angled or dirty plates; treat it as a hint.
- Speed: 22-31 frames/s for the model alone on an Apple M4, 4-7 frames/s for the whole app at 1080p (face
  locator, zoom pass, JPEG work).

## Run it

```bash
git clone https://github.com/NamanVasani/HELMET_DETECTION.git && cd HELMET_DETECTION
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
brew install tesseract                 # optional: number-plate text
.venv/bin/python app.py                # downloads + checks the weights on first run
```

Open **http://127.0.0.1:8003** and create the admin account. Try **Live → Analyze a saved video** with
`samples/sample-clip.mp4` (build it with `.venv/bin/python scripts/make_sample_clip.py`).
`python dashboard.py` runs only the review dashboard. Docker, Linux service, CCTV, alerts, backups and all settings
are in the [user guide](docs/USER_GUIDE.md). A free Hugging Face Spaces demo is ready to deploy: see
[DEPLOY.md](DEPLOY.md).

Tests: `.venv/bin/pip install -r requirements-dev.txt && .venv/bin/python -m pytest` (134 tests; 2 need the downloaded weights) and
`npm ci && node tests/test_camera_page.js` (browser UI in jsdom). CI runs both plus `ruff`.

## Tech stack

| Area | Tools |
|---|---|
| Model | PyTorch, Ultralytics YOLOv8n, ByteTrack, OpenCV YuNet face locator, Tesseract OCR |
| ML hygiene | validation-only threshold tuning, SHA-256-bound calibration, byte / filename / perceptual-hash leakage audit, guarded retraining |
| Backend | Python 3.12, FastAPI, SQLite, scrypt passwords, strict CSP, HTTPS on the LAN |
| Frontend | vanilla JS, no build step, works under a strict Content Security Policy |
| Ops | GitHub Actions (ruff, pytest, jsdom), Docker, launchd / systemd, GitHub Pages, Gradio for the Space demo |

```
helmet/detection/   model, thresholds, zoom/focus, per-source pipeline, detector loop
helmet/events/      SQLite index, evidence files, plate OCR, retention, export
helmet/web/         FastAPI server, security middleware, routes, dashboard UI
scripts/            train, evaluate, audit, retrain, record demo, build Space, install service
tests/              pytest / unittest suite + jsdom browser test
```

Sample photos: Roboflow Universe datasets, CC BY 4.0 ([attribution](samples/ATTRIBUTION.md)).
Privacy and data handling: [PRIVACY.md](PRIVACY.md).
