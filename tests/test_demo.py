from pathlib import Path
import tempfile
import unittest

import cv2

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "best.pt"


@unittest.skipUnless(WEIGHTS.is_file(), "needs the trained weights (python scripts/fetch_model.py)")
class DemoInferenceTests(unittest.TestCase):
    """Real-model checks for the Hugging Face demo (skipped in CI, which has no weights)."""

    @classmethod
    def setUpClass(cls):
        from helmet.demo import load_model
        cls.model = load_model(WEIGHTS)

    def test_sample_photo_gets_helmet_boxes_at_calibrated_thresholds(self):
        from helmet.demo import annotate_image
        from helmet.detection import FULL_FRAME_THRESHOLDS
        image = cv2.cvtColor(cv2.imread(str(ROOT / "samples/riders-1.jpg")), cv2.COLOR_BGR2RGB)
        annotated, counts, detections = annotate_image(self.model, image)
        self.assertEqual(annotated.shape, image.shape)
        self.assertGreaterEqual(counts["helmet"], 1)
        for item in detections:
            if item["class_name"] in FULL_FRAME_THRESHOLDS:
                self.assertGreaterEqual(item["confidence"], FULL_FRAME_THRESHOLDS[item["class_name"]])

    def test_short_video_is_tracked_and_written(self):
        from helmet.demo import annotate_video
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "clip.mp4"
            frame = cv2.imread(str(ROOT / "samples/riders-1.jpg"))
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, frame.shape[1::-1])
            for _ in range(12):
                writer.write(frame)
            writer.release()
            path, summary = annotate_video(self.model, source, Path(temp) / "out.mp4", max_seconds=1)
            self.assertTrue(path.is_file())
            self.assertEqual(summary["frames"], 10)
            self.assertGreaterEqual(summary["tracked_heads"]["helmet"], 1)


if __name__ == "__main__":
    unittest.main()
