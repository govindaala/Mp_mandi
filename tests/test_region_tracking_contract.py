import unittest

from pathlib import Path
import tempfile
import numpy as np
import cv2

from src.region_tracking import track_regions_with_boxes


class RegionTrackingContractTests(unittest.TestCase):
    def test_empty_regions_rejected_before_model_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = Path(tmp) / "frames"
            frames.mkdir()
            cv2.imwrite(str(frames / "00000.jpg"), np.zeros((64, 64, 3), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "At least one"):
                track_regions_with_boxes(frames, Path(tmp) / "masks", [], "x.pt", "x.yaml")

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = Path(tmp) / "frames"
            frames.mkdir()
            cv2.imwrite(str(frames / "00000.jpg"), np.zeros((64, 64, 3), dtype=np.uint8))
            regions = [
                {"id": 1, "name": "person", "box_xyxy": [1, 1, 30, 60]},
                {"id": 1, "name": "guitar", "box_xyxy": [20, 20, 60, 50]},
            ]
            with self.assertRaisesRegex(ValueError, "unique"):
                track_regions_with_boxes(frames, Path(tmp) / "masks", regions, "x.pt", "x.yaml")


if __name__ == "__main__":
    unittest.main()
