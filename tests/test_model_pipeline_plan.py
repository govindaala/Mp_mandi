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

    def test_magic_animate_is_research_candidate_not_production(self):
        data = json.loads(Path("config/replacement_model.json").read_text())
        self.assertEqual(data["model_family"], "MagicAnimate (evaluation candidate; not yet selected for production)")
        self.assertFalse(data["allow_gpu_launch"])
        self.assertEqual(data["production_adapter_status"], "not_implemented")
        self.assertEqual(data["base_model_repository"], "stable-diffusion-v1-5/stable-diffusion-v1-5")
        self.assertEqual(data["license_status"]["code"], "BSD-3-Clause")
        self.assertEqual(data["license_status"]["base_model"], "CreativeML OpenRAIL-M")

    def test_mimicmotion_is_rejected_for_production_by_license(self):
        data = json.loads(Path("config/replacement_model.json").read_text())
        rejected = data["rejected_candidate"]
        self.assertEqual(rejected["name"], "Tencent MimicMotion 1.1")
        self.assertIn("prohibits commercial/production use", rejected["reason"])

    def test_no_wan_and_no_gpu_launch(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertFalse(data["target_runtime"]["launch_enabled"])
        serialized = json.dumps(data).lower()
        self.assertNotIn("wan2.1", serialized)
        self.assertNotIn("wan2.2", serialized)


if __name__ == "__main__":
    unittest.main()
