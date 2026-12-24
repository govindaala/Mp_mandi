import json
import unittest
from pathlib import Path


class ModelPipelinePlanTests(unittest.TestCase):
    def test_pipeline_is_sequential_and_gpu_models_are_unloaded(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertEqual([s["order"] for s in data["stages"]],
                         list(range(1, len(data["stages"]) + 1)))
        gpu_stages = [s for s in data["stages"] if s["gpu_load"]]
        self.assertTrue(all(s["unload_after"] for s in gpu_stages))
        self.assertEqual(data["gpu_memory_policy"]["max_concurrent_gpu_models"], 1)

    def test_gpu_launch_is_disabled_until_quality_gates_pass(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertFalse(data["target_runtime"]["launch_enabled"])
        self.assertGreaterEqual(len(data["selection_policy"]["do_not_launch_until"]), 4)

    def test_default_full_body_model_is_not_face_only_model(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertEqual(data["selection_policy"]["default_full_body_candidate"],
                         "One-to-All Animation 1.3B_2")
        face_stage = next(s for s in data["stages"] if s["name"] == "face_swap_alternative")
        self.assertIn("Do not add to the default path", face_stage["known_gap"])


if __name__ == "__main__":
    unittest.main()
