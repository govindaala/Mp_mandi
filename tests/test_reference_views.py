import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.reference_views import split_contact_sheet, select_single_reference


class ReferenceViewTests(unittest.TestCase):
    def test_splits_five_view_contact_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sheet = root / "sheet.png"
            Image.new("RGB", (500, 100), "white").save(sheet)
            views = split_contact_sheet(sheet, root / "views", views=5)
            self.assertEqual(len(views), 5)
            self.assertEqual([Image.open(p).size for p in views], [(100, 100)] * 5)

    def test_selects_front_view_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(5):
                p = root / f"view{i+1}.png"
                Image.new("RGB", (50, 50)).save(p)
                paths.append(p)
            self.assertEqual(select_single_reference(paths), paths[0].resolve())

    def test_rejects_missing_preferred_view(self):
        with self.assertRaises(ValueError):
            select_single_reference([], preferred_view=1)


if __name__ == "__main__":
    unittest.main()
