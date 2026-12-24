import tempfile
import unittest
from pathlib import Path

from src.output_validation import validate_frame_sequence


class FrameSequenceValidationTests(unittest.TestCase):
    def test_accepts_contiguous_zero_based_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("00000.png", "00001.png", "00002.png"):
                (root / name).write_bytes(b"png-placeholder")
            frames = validate_frame_sequence(root, expected_count=3)
            self.assertEqual([p.name for p in frames], ["00000.png", "00001.png", "00002.png"])

    def test_rejects_missing_middle_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("00000.png", "00002.png"):
                (root / name).write_bytes(b"png-placeholder")
            with self.assertRaisesRegex(ValueError, "no gaps"):
                validate_frame_sequence(root)

    def test_rejects_wrong_frame_count(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "00000.png").write_bytes(b"png-placeholder")
            with self.assertRaisesRegex(ValueError, "count mismatch"):
                validate_frame_sequence(root, expected_count=2)

    def test_rejects_nonzero_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "00001.png").write_bytes(b"png-placeholder")
            with self.assertRaisesRegex(ValueError, "no gaps"):
                validate_frame_sequence(root)


if __name__ == "__main__":
    unittest.main()
