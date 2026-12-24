import tempfile
import unittest
from pathlib import Path

from src.job_inputs import validate_reference_images


class JobInputTests(unittest.TestCase):
    def test_requires_at_least_one_reference(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            validate_reference_images([])

    def test_rejects_missing_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Unsupported or missing"):
                validate_reference_images([Path(tmp) / "missing.png"])

    def test_rejects_too_many_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.png" for i in range(7)]
            with self.assertRaisesRegex(ValueError, "At most"):
                validate_reference_images(paths)


if __name__ == "__main__":
    unittest.main()
