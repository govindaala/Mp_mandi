import unittest

from src.gpu_batch_manager import split_frame_ranges


class FrameBatchTests(unittest.TestCase):
    def test_batches_cover_every_frame_once_for_emission(self):
        total = 31
        batches = split_frame_ranges(total, batch_size=8, overlap=2)
        emitted = []
        for batch in batches:
            emitted.extend(range(batch["emit_start"], batch["emit_end"]))
            self.assertGreater(batch["context_end"], batch["context_start"])
        self.assertEqual(emitted, list(range(total)))

    def test_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            split_frame_ranges(10, batch_size=8, overlap=8)


if __name__ == "__main__":
    unittest.main()
