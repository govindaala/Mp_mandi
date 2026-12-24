import unittest

from src.florence2_objects import choose_largest_detection


class FlorenceSelectionTests(unittest.TestCase):
    def test_largest_heuristic_requires_explicit_label(self):
        items = [
            {"id": 1, "label": "person", "area": 100},
            {"id": 2, "label": "person", "area": 400},
            {"id": 3, "label": "guitar", "area": 250},
        ]
        self.assertEqual(choose_largest_detection(items, "person")["id"], 2)

    def test_missing_label_fails_instead_of_guessing(self):
        with self.assertRaises(ValueError):
            choose_largest_detection([], "person")


if __name__ == "__main__":
    unittest.main()
