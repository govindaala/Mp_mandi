import unittest

from src.one_to_all_adapter import validate_inputs


class OneToAllAdapterContractTests(unittest.TestCase):
    def test_rejects_multiple_reference_images_instead_of_ignoring_them(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate_inputs(["ref_a.png", "ref_b.png"])

    def test_rejects_zero_reference_images(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate_inputs([])


if __name__ == "__main__":
    unittest.main()
