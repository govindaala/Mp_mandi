import unittest

from src.one_to_all_adapter import build_pipeline, validate_inputs


class RetiredOneToAllAdapterTests(unittest.TestCase):
    def test_legacy_input_validator_fails_before_model_loading(self):
        with self.assertRaisesRegex(RuntimeError, "retired"):
            validate_inputs(["ref.png"])

    def test_legacy_pipeline_builder_fails_before_model_loading(self):
        with self.assertRaisesRegex(RuntimeError, "retired"):
            build_pipeline()


if __name__ == "__main__":
    unittest.main()
