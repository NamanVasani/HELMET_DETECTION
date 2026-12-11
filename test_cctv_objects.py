import os
import unittest
from unittest import mock

import numpy as np

from cctv import objects


class _T:
    def __init__(self, rows):
        self._rows = rows

    def tolist(self):
        return self._rows


class _Boxes:
    def __init__(self, xyxy, conf, cls, ids=None):
        self.xyxy, self.conf, self.cls = _T(xyxy), _T(conf), _T(cls)
        self.id = None if ids is None else _T(ids)

    def __len__(self):
        return len(self.xyxy.tolist())


class _Result:
    names = {0: "person", 2: "car", 19: "cow"}

    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    names = _Result.names

    def __init__(self, boxes):
        self.boxes, self.calls = boxes, []

    def track(self, frame, **kwargs):
        self.calls.append(("track", kwargs))
        return [_Result(self.boxes)]

    def predict(self, frame, **kwargs):
        self.calls.append(("predict", kwargs))
        return [_Result(self.boxes)]


FRAME = np.zeros((120, 160, 3), dtype=np.uint8)


class DetectObjectsTest(unittest.TestCase):
    def test_output_format(self):
        model = FakeModel(_Boxes([[1.2, 2.6, 30.4, 40.5], [5, 5, 9, 9]], [0.9, 0.5], [0, 19], [7, 8]))
        out = objects.detect_objects(FRAME, detector=objects.ObjectDetector(model=model))
        self.assertEqual(out[0], {"class_name": "person", "confidence": 0.9, "bbox": [1, 3, 30, 40], "track_id": 7})
        self.assertEqual(out[1]["class_name"], "cow")
        self.assertEqual(set(out[1]), {"class_name", "confidence", "bbox", "track_id"})
        kind, kwargs = model.calls[0]
        self.assertEqual(kind, "track")
        self.assertEqual(kwargs["conf"], 0.35)
        self.assertEqual(kwargs["classes"], sorted(objects.CCTV_CLASSES))

    def test_untracked_ids_are_none_and_predict_mode(self):
        model = FakeModel(_Boxes([[0, 0, 4, 4]], [0.6], [2]))
        out = objects.ObjectDetector(model=model, track=False).detect(FRAME, classes=["car", 0], conf=0.5)
        self.assertIsNone(out[0]["track_id"])
        self.assertEqual(model.calls[0][0], "predict")
        self.assertEqual(model.calls[0][1]["classes"], [0, 2])

    def test_unknown_class_names_skip_model(self):
        model = FakeModel(_Boxes([], [], []))
        self.assertEqual(objects.ObjectDetector(model=model).detect(FRAME, classes=["auto-rickshaw"]), [])
        self.assertEqual(model.calls, [])

    def test_empty_result(self):
        self.assertEqual(objects.ObjectDetector(model=FakeModel(_Boxes([], [], []))).detect(FRAME), [])

    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(objects.enabled())
        with mock.patch.dict(os.environ, {"HELMET_CCTV_OBJECTS": "1"}):
            self.assertTrue(objects.enabled())

    def test_draw_objects(self):
        frame = FRAME.copy()
        objects.draw_objects(frame, [{"class_name": "dog", "confidence": 0.8, "bbox": [10, 10, 50, 50], "track_id": 3}])
        self.assertTrue(frame.any())


if __name__ == "__main__":
    unittest.main()
