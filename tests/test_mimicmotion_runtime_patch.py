import unittest

from src.mimicmotion_runtime_patch import validate_tile_configuration


class MimicMotionTileTests(unittest.TestCase):
    def test_eight_frame_tile_has_one_window(self):
        self.assertEqual(validate_tile_configuration(8, 8, 2), [list(range(8))])

    def test_long_video_windows_overlap_by_two(self):
        windows = validate_tile_configuration(14, 8, 2)
        self.assertEqual(windows[0], list(range(8)))
        self.assertEqual(windows[1], [0, 6, 7, 8, 9, 10, 11, 12])
        self.assertEqual(windows[-1][-1], 13)
        self.assertTrue(all(len(window) == 8 for window in windows))

    def test_less_than_tile_size_fails_before_inference(self):
        with self.assertRaisesRegex(ValueError, "at least tile_size=8"):
            validate_tile_configuration(7, 8, 2)

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            validate_tile_configuration(8, 8, 8)


if __name__ == "__main__":
    unittest.main()
