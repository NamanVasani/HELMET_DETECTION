---
title: Helmet Detection
emoji: 🏍️
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
short_description: YOLOv8 helmet / no-helmet detection for two-wheeler riders
---

# Helmet detection demo

Upload a photo or a short clip of two-wheeler riders. The model draws **helmet** (green) and **no-helmet** (red)
boxes, plus rider, bike and number plate where it finds them. Thresholds are the ones tuned on validation data in
the main project; nothing you upload is stored.

Known limits: trained on public dataset photos, not your cameras. Rider and bike recall is about 0.4 on the test
split, and no-helmet precision about 0.8, so expect some misses and false alarms; the full app sends every case to a
human reviewer for that reason.

Code, results and limitations: https://github.com/NamanVasani/HELMET_DETECTION
Sample photos: Roboflow Universe datasets, CC BY 4.0 (see `samples/ATTRIBUTION.md`).
