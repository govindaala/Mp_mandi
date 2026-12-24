import json
import unittest
from pathlib import Path


class ModelPipelinePlanTests(unittest.TestCase):
    def test_pipeline_is_sequential_and_gpu_models_are_unloaded(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertEqual([s["order"] for s in data["stages"]], list(range(1, len(data["stages"]) + 1)))
        self.assertTrue(all(s["unload_after"] for s in data["stages"] if s["gpu_load"]))
        self.assertEqual(data["gpu_memory_policy"]["max_concurrent_gpu_models"], 1)

    def test_gpu_launch_is_disabled_until_quality_gates_pass(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertFalse(data["target_runtime"]["launch_enabled"])
        self.assertGreaterEqual(len(data["selection_policy"]["do_not_launch_until"]), 6)

    def test_mimicmotion_is_selected_as_research_candidate(self):
        model = json.loads(Path("config/replacement_model.json").read_text())
        pipeline = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertEqual(model["model_family"], "Tencent MimicMotion")
        self.assertEqual(model["status"], "candidate_research_only")
        self.assertFalse(model["allow_gpu_launch"])
        self.assertIn("MimicMotion", pipeline["selection_policy"]["default_full_body_candidate"])

    def test_no_wan_in_default_path(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertFalse(data["target_runtime"]["launch_enabled"])
        serialized = json.dumps(data).lower()
        self.assertNotIn("wan2.1", serialized)
        self.assertNotIn("wan2.2", serialized)


if __name__ == "__main__":
    unittest.main()
