"""Evaluate recorded YOLO splits; tune on validation and freeze thresholds for test."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python scripts/<name>.py`

from helmet.detection import EXPECTED_CLASSES, MODEL_PATH, INFERENCE_SIZE  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def thresholds_from_validation(metrics):
    thresholds = {}
    for row, class_id in enumerate(metrics.box.ap_class_index):
        name = metrics.names[int(class_id)]
        if name in {"helmet", "no-helmet"}:
            index = int(np.argmax(metrics.box.f1_curve[row]))
            thresholds[name] = round(float(metrics.box.px[index]), 4)
    if set(thresholds) != {"helmet", "no-helmet"}:
        raise ValueError("Validation must include both helmet classes")
    return thresholds


NEAR_DUPLICATE_DISTANCE = 6  # of 64 dHash bits; re-encoded, resized or lightly augmented copies land at 0-6


def perceptual_hash(path):
    """64-bit difference hash (dHash): survives re-encoding, resizing and small brightness changes.

    None for files OpenCV cannot decode.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


class NearDuplicateIndex:
    """Hamming-distance lookup of earlier images' perceptual hashes (vectorised; fine for ~10k images)."""

    def __init__(self):
        self.hashes, self.items = [], []

    def nearest(self, value):
        if value is None or not self.hashes:
            return None, None
        known = np.array(self.hashes, dtype=np.uint64)
        distances = np.unpackbits((known ^ np.uint64(value)).view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        index = int(np.argmin(distances))
        return int(distances[index]), self.items[index]

    def add(self, value, item):
        if value is not None:
            self.hashes.append(value)
            self.items.append(item)


def split_audit(dataset, near_distance=NEAR_DUPLICATE_DISTANCE):
    """Exclude val/test images that repeat an earlier split: identical bytes, shared source filename, or a
    perceptual-hash near-duplicate (re-encoded / resized / augmented copy). near_distance=-1 turns that off."""
    root = Path(dataset.get("path", "."))
    seen, names, overlaps, counts, eligible = {}, {}, [], {}, {}
    near = NearDuplicateIndex()
    reasons = {"identical bytes": 0, "shared source filename": 0, "perceptual near-duplicate": 0}
    for split in ("train", "val", "test"):
        images = sorted((root / dataset[split]).glob("*"))
        images = [path for path in images if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        counts[split] = len(images)
        eligible[split] = []
        for path in images:
            digest = sha256(path)
            source_name = re.sub(r"^ds\d+_", "", path.name).split(".rf.")[0]
            previous = seen.get(digest) or names.get(source_name)
            reason = "identical bytes" if digest in seen else "shared source filename"
            fingerprint = perceptual_hash(path) if near_distance >= 0 else None
            if not previous and split != "train" and fingerprint is not None:
                distance, match = near.nearest(fingerprint)
                if distance is not None and distance <= near_distance and match[0] != split:
                    previous, reason = match, "perceptual near-duplicate"
            if previous and split != "train":
                overlaps.append({"first_split": previous[0], "second_split": split,
                                 "first_image": previous[1], "second_image": path.name, "reason": reason})
                reasons[reason] += 1
            else:
                eligible[split].append(str(path.resolve()))
            seen.setdefault(digest, (split, path.name))
            names.setdefault(source_name, (split, path.name))
            near.add(fingerprint, (split, path.name))
    return {"images": counts, "eligible_images": {split: len(paths) for split, paths in eligible.items()},
            "excluded_overlaps": overlaps, "excluded_by_reason": reasons,
            "near_duplicate_max_distance": near_distance,
            "limit": ("Byte hashes, source names and a 64-bit dHash catch copies and light edits, not heavy crops, "
                      "flips or different frames of the same scene; they cannot prove scene independence.")}, eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "merged_dataset/data.yaml")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "reports")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prefix", default=None,
                        help="evaluate only images whose filename starts with this source prefix (e.g. ds1_, "
                             "the only source that annotates rider and bike)")
    parser.add_argument("--near-duplicate-distance", type=int, default=NEAR_DUPLICATE_DISTANCE,
                        help="max dHash Hamming distance (of 64) counted as leakage; -1 disables the check")
    parser.add_argument("--audit-only", action="store_true",
                        help="only run the split leakage audit and write reports/split-audit.json (no model needed)")
    args = parser.parse_args()
    dataset = yaml.safe_load(args.data.read_text())
    if dataset["names"] != EXPECTED_CLASSES:
        raise ValueError("Dataset classes do not match the detector")
    if "path" not in dataset or not Path(dataset["path"]).is_absolute():
        dataset["path"] = str((args.data.parent / dataset.get("path", ".")).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    audit, eligible = split_audit(dataset, args.near_duplicate_distance)
    if args.audit_only:
        summary = {key: value for key, value in audit.items() if key != "excluded_overlaps"}
        summary["audited_at"] = datetime.now(timezone.utc).isoformat()
        summary["examples"] = audit["excluded_overlaps"][:20]
        (args.output / "split-audit.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({key: summary[key] for key in ("images", "eligible_images", "excluded_by_reason")}, indent=2))
        return
    if args.prefix:
        eligible = {split: [p for p in paths if Path(p).name.startswith(args.prefix)]
                    for split, paths in eligible.items()}
        audit["prefix_filter"] = args.prefix
        audit["eligible_after_prefix"] = {split: len(paths) for split, paths in eligible.items()}
    for split in ("val", "test"):
        if not eligible[split]:
            raise ValueError(f"No nonoverlapping {split} images remain")
        listing = (args.output / f"{split}-images.txt").resolve()
        listing.write_text("\n".join(eligible[split]) + "\n")
        dataset[split] = str(listing)
    resolved = args.output / "evaluation-data.yaml"
    resolved.write_text(yaml.safe_dump(dataset))
    report = {"evaluated_at": datetime.now(timezone.utc).isoformat(), "model_sha256": sha256(args.model),
              "imgsz": INFERENCE_SIZE, "device": args.device, "iou_nms": 0.4,
              "dataset_audit": audit, "splits": {},
              "limitations": ["These source dataset splits are not new independent road footage.",
                              "Mixed annotations and augmented scene leakage can affect results.",
                              "Full-frame metrics do not validate zoom-crop thresholds or temporal event accuracy."]}
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2))
    model = YOLO(args.model)
    for split in ("val", "test"):
        metrics = model.val(data=str(resolved), split=split, imgsz=INFERENCE_SIZE, batch=4,
                            device=args.device, workers=0, plots=False, conf=0.001, iou=0.4,
                            project=str(args.output), name=split, exist_ok=True, verbose=False)
        if split == "val":
            report["full_frame_thresholds"] = thresholds_from_validation(metrics)
        fixed = {}
        for row, class_id in enumerate(metrics.box.ap_class_index):
            name = metrics.names[int(class_id)]
            if name in report["full_frame_thresholds"]:
                threshold = report["full_frame_thresholds"][name]
                fixed[name] = {"threshold": threshold,
                               "precision": float(np.interp(threshold, metrics.box.px, metrics.box.p_curve[row])),
                               "recall": float(np.interp(threshold, metrics.box.px, metrics.box.r_curve[row]))}
        report["splits"][split] = {"per_class": metrics.summary(), "metrics": metrics.results_dict,
                                    "speed_ms_per_image": metrics.speed,
                                    "interpolated_at_validation_thresholds": fixed}
        text = json.dumps(report, indent=2, default=lambda value: value.item())
        (args.output / "evaluation.json").write_text(text)
        print(f"Saved {split} evaluation to {args.output / 'evaluation.json'}", flush=True)
    calibration = {"model_sha256": report["model_sha256"], "source": "validation maximum class F1 after excluding known overlaps",
                   "imgsz": INFERENCE_SIZE, "full_frame": report["full_frame_thresholds"],
                   "zoom_crop": 0.50, "zoom_limit": "Uncalibrated; needs labeled crop footage."}
    (args.output / "thresholds.json").write_text(json.dumps(calibration, indent=2))


if __name__ == "__main__":
    main()
